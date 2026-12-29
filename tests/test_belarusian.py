"""Verification tests for Belarusian liltts-be (BelG2P front end, Mode B alignment, v2 model, ONNX)."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from liltts.be_ipa_map import (
    BELG2P_TO_CANONICAL,
    BE_SYMBOLS,
    LV60_ALIGNER_MAP,
    collapse_mode_b_spans,
    expand_phones_for_aligner,
    phonemize_from_belg2p_ipa,
)
from liltts import normalize_llm
from liltts.belg2p_backend import needs_normalization, normalize_text, text_to_belg2p_ipa
from liltts.checkpoint import load_checkpoint, write_container
from liltts.config import NEURAL, Config, data_config
from liltts.export import SingleUtterance, export_onnx
from liltts.network import Network
from liltts.speak import read_speed_tags, speak, split_sentences
from liltts.text import (
    FRONTEND_IDENTITY,
    MARK,
    SOUNDING_IDS,
    SYMBOLS,
    UnreadableText,
    frontend_fingerprint,
    phonemize,
    phonemize_with_focus,
)


SENTENCES = (
    "Раздзел другі. Уінстан ужо ўзяўся за ручку, каб расчыніць дзверы.",
    "Больш за ўсё яго ўразіў спалоханы твар жанчыны!",
    "Аб'ём пад'езда — гэта «дробязь», праўда?",
    "Не ведаю, хто гэта… Адзін з нас, па-мойму.",
)


def test_inventory_and_config_be():
    assert SYMBOLS == BE_SYMBOLS
    assert len(SYMBOLS) == 106
    assert FRONTEND_IDENTITY["language"] == "be"
    assert FRONTEND_IDENTITY["phonemizer"] == "belg2p"
    cfg = data_config(ROOT / "config_be.json")
    assert cfg.symbol_count == 106
    assert cfg.voice_names == ("MALE1", "FEMALE1")
    assert cfg.text_loops == 3 and cfg.prosody_loops == 3
    assert cfg.acoustic_voices is True
    assert len(frontend_fingerprint()) == 64


def test_rust_and_python_share_the_tables():
    import be_phonemizer

    assert tuple(be_phonemizer.symbols()) == BE_SYMBOLS
    for ipa, symbol in BELG2P_TO_CANONICAL.items():
        ids, _, unknown = be_phonemizer.tokenize_ipa(ipa)
        assert [BE_SYMBOLS[i] for i in ids] == ["<bos>", symbol, "<eos>"] and not unknown


@pytest.mark.parametrize("sentence", SENTENCES)
def test_phonemization(sentence):
    ph = phonemize(sentence)
    assert ph.symbols[0] == "<bos>" and ph.symbols[-1] == "<eos>"
    assert len(ph.ids) == len(ph.symbols) == len(ph.stress)
    assert not ph.unknown and SOUNDING_IDS.intersection(ph.ids)
    reference = phonemize_from_belg2p_ipa(text_to_belg2p_ipa(sentence))
    assert ph.ids == list(reference.ids) and ph.stress == list(reference.stress)


def test_stress_is_filled_in_and_marks_in_the_text_win():
    assert sum(phonemize("Прывітанне, свет").stress) == 2
    assert phonemize("му\u0301ка").stress != phonemize("мука\u0301").stress
    assert "ˈbra" in text_to_belg2p_ipa("О'Браен")       # from be_stress.txt


@pytest.mark.parametrize("bad", ["", "  \n", None, 5])
def test_empty_text_is_invalid(bad):
    with pytest.raises(ValueError):
        phonemize(bad)


def test_text_that_needs_normalization():
    assert needs_normalization("Звычайны сказ, без лічбаў.") is None
    assert needs_normalization("Пяць руб. за кнігу.") == ("abbreviation", "руб.")
    assert needs_normalization("Ён паехаў у ЗША.") == ("acronym", "ЗША")
    assert needs_normalization("Было 15 чалавек.")[0] == "character"


def test_numbers_and_abbreviations_are_read_in_words():
    assert normalize_text("У 2024 годзе каля 15 чалавек.") == (
        "У дзве тысячы дваццаць чацвёртым годзе каля пятнаццаці чалавек.")
    assert normalize_text("*5 руб.*\n[speed=0.8]10:30[/speed]").splitlines()[0] == "*пяць рублёў*"
    plain = "Звычайны *сказ* з [speed=0.8]тэгам[/speed]."
    assert normalize_text(plain) == plain
    for text in ("15 км/г", "24.06.2024", "Wi-Fi", "ЗША", "10 %", "50 °C", "т. зв. «горад»"):
        assert not phonemize(text).unknown, text
        assert phonemize(text) == phonemize(normalize_text(text), normalize=False), text
        assert phonemize(text) != phonemize(text, normalize=False), text


def test_synthesis_gets_two_short_t():
    for text, symbols in (("фрагмент тэксту", "n t t ɛ"), ("кот трогаў", "ɔ t t r"), ("Дзед так", "ɛ t t a")):
        long, split = phonemize(text), phonemize(text, split_long=True)
        assert "tː" in long.symbols and symbols in " ".join(split.symbols)
        assert len(split.ids) == len(split.symbols) == len(split.stress) == len(long.ids) + 1
        assert sum(split.stress) == sum(long.stress)
    assert phonemize(f"кот {MARK}тут", split_long=True).marks == [4]
    _, focus = phonemize_with_focus("Дзед *так* і не дачакаўся.", split_long=True)
    assert len(focus) == len(phonemize("Дзед так і не дачакаўся.", split_long=True).ids)
    assert phonemize("аддаць", split_long=True) == phonemize("аддаць")


def test_gemini_is_called_once_and_bad_answers_are_dropped(tmp_path, monkeypatch):
    monkeypatch.delenv(normalize_llm.KEY_VARIABLE, raising=False)
    with pytest.raises(RuntimeError):
        normalize_llm.GeminiNormalizer(tmp_path / "cache.jsonl")
    monkeypatch.setenv(normalize_llm.KEY_VARIABLE, "test")
    answers = {"Было 15 чалавек.": "Было пятнаццаць чалавек.\n", "Код 7": "SKIP", "Кошт 5 руб.": "Кошт 5 рублёў."}
    asked = []

    def ask(text, model, key):
        asked.append(text)
        return answers[text]

    for _ in range(2):      # the second time everything comes from the file
        normalizer = normalize_llm.GeminiNormalizer(tmp_path / "cache.jsonl", ask=ask)
        assert [normalizer(text) for text in answers] == ["Было пятнаццаць чалавек.", None, None]
    assert asked == list(answers)


def test_nothing_to_pronounce():
    with pytest.raises(UnreadableText):
        phonemize("?! …")


def test_speed_mark_and_focus_markup():
    # BelG2P joins "расчыніць дзверы" into one phonetic word.
    ph = phonemize(f"Трэба расчыніць {MARK}дзверы хутка.")
    assert ph.symbols[ph.marks[0]] == "d͡zʲː"

    clean = phonemize("Трэба расчыніць дзверы хутка.")
    for word, sound in (("дзверы", "d͡zʲːvʲɛrɨ"), ("хутка", "xutka")):
        ph_f, focus = phonemize_with_focus("Трэба расчыніць дзверы хутка.".replace(word, f"*{word}*"))
        assert ph_f.ids == clean.ids and len(focus) == len(ph_f.ids)
        assert "".join(s for s, on in zip(ph_f.symbols, focus) if on) == sound
    assert phonemize_with_focus("Трэба хутка.")[1] is None

    plain, changes = read_speed_tags("Добры дзень, [speed=0.8]паважаныя сябры[/speed]!")
    assert plain == "Добры дзень, паважаныя сябры!"
    assert len(changes) == 2

    sents = split_sentences("Добры дзень! Як вашы справы? Усё добра ў нас.")
    assert len(sents) == 3


def test_mode_b_geminate_expand_and_collapse():
    vocab = {tok: i + 1 for i, tok in enumerate(sorted({t for seq in LV60_ALIGNER_MAP.values() for t in seq}))}
    symbols = ["<bos>", "nʲː", "a", "t͡s", "d͡z", "<eos>"]
    ctc_labels, phone_groups = expand_phones_for_aligner(symbols, vocab, LV60_ALIGNER_MAP)
    # nʲː -> 2 tokens, a -> 1, t͡s -> 1, d͡z -> 2 => 6 total CTC labels
    assert len(ctc_labels) == 6
    assert phone_groups == [(1, 2), (2, 1), (3, 1), (4, 2)]

    flat_spans = [(0, 2), (3, 5), (6, 8), (9, 10), (11, 12), (13, 15)]
    log_probs = np.full((16, len(vocab) + 1), -0.2, dtype=np.float32)
    collapsed, probs = collapse_mode_b_spans(flat_spans, phone_groups, log_probs, ctc_labels)
    assert collapsed == [(0, 5), (6, 8), (9, 10), (11, 15)]
    assert len(probs) == 4 and all(0 < p <= 1 for p in probs)


def test_be_v2_network_flow_and_onnx_export(tmp_path):
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")

    from attach_generator import attach
    from generator_parts import new_flow_head, new_head, new_vocoder

    cfg = Config(
        voice_names=("MALE1", "FEMALE1"),
        symbol_count=106,
        model_width=64, attention_heads=4, block_inner_width=128, timing_width=32,
        text_blocks=2, prosody_blocks=2, acoustic_blocks=2,
        text_loops=3, prosody_loops=3,
        acoustic_voices=True,
    )
    ac_model = Network(cfg).eval()
    ac_path = tmp_path / "ac.pt"
    write_container(ac_path, ac_model, step=1000)

    mu = new_head(cfg, 64, 2, 100)
    flow = new_flow_head(cfg, mu, bands=100, small=True)
    voc = new_vocoder("64x2")
    combined = attach(
        torch.load(ac_path, map_location="cpu", weights_only=True),
        flow.state_dict(),
        voc.state_dict(),
        flow=True,
        flow_small=True,
    )
    model_path = tmp_path / "be_v2.pt"
    torch.save(combined, model_path)
    loaded = load_checkpoint(model_path)
    assert loaded.config.flow_head and loaded.config.flow_small
    assert loaded.config.text_loops == 3 and loaded.config.prosody_loops == 3

    onnx_path = tmp_path / "be_v2.onnx"
    meta = export_onnx(loaded, onnx_path)
    assert meta["sample_rate"] == 24000
    assert meta["voices"] == ["MALE1", "FEMALE1"]
    assert len(meta["symbols"]) == 106

    single = SingleUtterance(loaded).eval()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    tokens = torch.tensor([[1, 20, 97, 3, 25, 100, 6, 2]], dtype=torch.long)
    feed = {
        "tokens": tokens,
        "stress": torch.zeros_like(tokens),
        "voice": torch.tensor([0], dtype=torch.long),
        "speed": torch.tensor([1.0], dtype=torch.float32),
        "pitch_shift": torch.tensor([0.0], dtype=torch.float32),
        "pitch_range": torch.tensor([1.0], dtype=torch.float32),
    }
    with torch.no_grad():
        pt_audio, pt_dur = single(*feed.values())
    ort_audio, ort_dur = sess.run(None, {k: v.numpy() for k, v in feed.items()})
    assert np.array_equal(ort_dur, pt_dur.numpy())
    assert np.allclose(ort_audio, pt_audio.numpy(), atol=1e-4)

    wav, utts = speak(loaded, "Добры дзень! [speed=0.8]Гэта[/speed] праверка.", "FEMALE1", seed=0)
    assert wav.size > 0 and len(utts) == 2 and np.isfinite(wav).all()
    _, digits = speak(loaded, "[speed=0.8]15 чалавек[/speed]", "FEMALE1", seed=0)
    _, words = speak(loaded, "[speed=0.8]пятнаццаць чалавек[/speed]", "FEMALE1", seed=0)
    assert [u.ids for u in digits] == [u.ids for u in words]
