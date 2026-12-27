"""Speaking with the prosody of a recording (src/liltts/dub.py)."""

import numpy as np
import pytest
import torch

from liltts import cli, dub as module
from liltts.checkpoint import write_container
from liltts.config import Config
from liltts.dub import (align_reference, borrowed_prosody, counts_from_onsets, dub, place_pauses, predicted_counts,
                        read_reference, render, revoice, silence_noises, warped_boundaries)
from liltts.features import analyse
from liltts.network import Network, TooManyFrames
from liltts.text import SYMBOL_ID, phonemize

pytest.importorskip("librosa")
RATE, SHIFT = 24000, 256
SMALL = dict(voice_names=["Anna", "Borys"], model_width=16, attention_heads=2, block_inner_width=32, text_blocks=1,
             prosody_blocks=1, acoustic_blocks=1, timing_width=12)


def build(**changes):
    torch.manual_seed(0)
    model = Network(Config(**{**SMALL, **changes}))
    with torch.no_grad():
        model.timing_stage.readout.bias.copy_(torch.tensor([2.0, 0.0]))
    return model


@pytest.fixture(scope="module")
def model():
    return build()


@pytest.fixture(scope="module")
def vocoder():
    return build(waveform_method="neural", mel_stage_width=16, mel_stage_blocks=1, wave_stage_width=16, wave_stage_blocks=1)


@pytest.fixture(scope="module")
def recording():
    """Half a second of a gliding tone with harmonics between two silences."""
    seconds = np.arange(RATE // 2) / RATE
    phase = 2 * np.pi * np.cumsum(150 * 2 ** (seconds / 1.0)) / RATE
    tone = sum(np.sin(n * phase) / n for n in range(1, 8)) * 0.1
    return np.concatenate([np.zeros(3000), tone, np.zeros(3100)]).astype(np.float32)


def ids(symbols):
    return [SYMBOL_ID[s] for s in symbols.split()]


# --- frames of the symbols -------------------------------------------------------------------------

def test_silence_goes_to_the_symbols_that_may_be_silent():
    symbols = ids("<bos> t a <sp> k a . <eos>")
    silent = np.zeros(60, dtype=bool)
    silent[:10] = silent[25:35] = silent[50:] = True
    # The warping gave the leading silence to the first sound and the pause to the second.
    assert counts_from_onsets(symbols, [0, 15, 35, 42], silent) == [10, 5, 10, 10, 7, 8, 0, 10]
    # The same pause given to the sound after it.
    assert counts_from_onsets(symbols, [0, 15, 25, 42], silent) == [10, 5, 10, 10, 7, 8, 0, 10]
    # A short gap is the closure of a stop, not a pause.
    silent[30:35] = False
    assert counts_from_onsets(symbols, [0, 15, 30, 42], silent)[3] == 0


@pytest.mark.parametrize("onsets", [[0, 0, 0, 0], [59, 59, 59, 59], [30, 10, 20, 5]])
@pytest.mark.parametrize("quiet", [False, True])
def test_every_sound_keeps_a_frame(onsets, quiet):
    symbols = ids("<bos> t a <sp> k a . <eos>")
    counts = counts_from_onsets(symbols, onsets, np.full(60, quiet))
    assert sum(counts) == 60 and min(counts) >= 0 and all(counts[k] >= 1 for k in (1, 2, 4, 5))


def test_too_short_a_recording():
    with pytest.raises(ValueError, match="too short"):
        counts_from_onsets(ids("t a k"), [0, 1, 2], np.zeros(2, dtype=bool))


def test_boundaries_follow_a_stretched_copy():
    own = np.random.default_rng(0).normal(size=(20, 6))
    reference = np.repeat(own, [1] * 10 + [3] * 10, axis=0)
    found, cost = warped_boundaries(own, reference, [0, 5, 10, 15])
    assert found.tolist() == [0, 5, 10, 25] and cost == pytest.approx(0.0, abs=1e-6)


def test_clicks_in_pauses_are_silence():
    silent = np.ones(400, dtype=bool)
    for first, stop in ((20, 100), (130, 150), (152, 160), (190, 210), (240, 330), (338, 346)):
        silent[first:stop] = False
    voice = np.zeros(400, dtype=bool)
    voice[30:90] = voice[195:205] = voice[250:320] = True
    cleaned = silence_noises(silent, lambda first, stop: voice[first:stop])
    assert cleaned[100:190].all()                                       # a click, in two pieces
    assert not cleaned[190:210].any()                                   # a short word has a voice
    assert not cleaned[338:346].any()                                   # the last consonant of a word
    assert np.array_equal(cleaned[:100], silent[:100]) and silent[130:150].sum() == 0


def test_pauses_are_placed_between_words():
    own = np.random.default_rng(0).normal(size=(60, 6))
    starts, words = list(range(0, 60, 5)), [0, 2, 5, 8, 10]             # words begin at frames 0, 10, 25, 40, 50
    slow = np.repeat(own, 2, axis=0)
    assert place_pauses(own, starts, words, [slow]) == [0]
    assert place_pauses(own, starts, words, [slow[:20], slow[20:80], slow[80:]]) == [0, 1, 3]


def test_a_pause_does_not_stretch_the_sounds_beside_it():
    symbols, silent = ids("t a <sp> k a"), np.zeros(100, dtype=bool)
    silent[20:80] = True

    class Stage:
        config = Config(**SMALL)

    def features(marks):
        mel = np.zeros((len(marks), 100), dtype=np.float32)
        for k, mark in enumerate(marks):
            mel[k, 20 * mark:20 * mark + 20] = 5.0
        return mel

    marks = [0] * 5 + [1] * 15 + [4] * 60 + [2] * 5 + [3] * 15
    wave = np.where(np.repeat(silent, SHIFT), 0.0, 0.1).astype(np.float32)
    measured = np.stack([np.zeros(100), ~silent, np.zeros(100)], axis=1).astype(np.float32)
    phonemes = type("Spoken", (), {"ids": symbols, "stress": [0] * 5})()
    patch = pytest.MonkeyPatch()
    with patch.context() as p:
        p.setattr(module, "predicted_counts", lambda *a: [10, 10, 0, 10, 10])
        p.setattr(module, "render", lambda model, spoken, voice, counts, *a: (counts, counts, None))
        p.setattr(module, "analyse_mel", lambda counts, config: features(np.repeat([0, 1, 4, 2, 3], counts)))
        counts, cost = align_reference(Stage, phonemes, (wave, features(marks), measured))
    assert sum(counts) == 100 and counts[2] >= 58          # the level is measured over windows that overlap
    assert np.allclose(np.cumsum(counts), [5, 20, 80, 85, 100], atol=2) and cost < 0.5


def test_the_model_may_be_slower_than_an_utterance(model, recording):
    spoken = phonemize("так, так, так, так")
    needed = sum(predicted_counts(model, spoken, "Anna"))
    small = build(frame_limit=needed - 5)
    with pytest.raises(TooManyFrames):
        render(small, spoken, "Anna")
    assert len(dub(small, spoken, "Anna", recording[:(needed - 10) * SHIFT]).samples) == min(len(recording), (needed - 10) * SHIFT)


# --- the prosody ------------------------------------------------------------------------------------

def test_melody_moves_into_the_register_of_the_voice():
    symbols, counts = ids("t a <sp> k a"), [5, 15, 10, 5, 15]
    own = torch.zeros(50, 3)
    own[:, 0], own[:, 1], own[:, 2] = 0.3, 1.0, -0.5
    melody = np.linspace(-0.6, -0.2, 50, dtype=np.float32)
    measured = np.stack([melody, np.ones(50), np.linspace(-6, -2, 50)], axis=1).astype(np.float32)
    result = borrowed_prosody(own, measured, counts, symbols)
    assert np.allclose(result[:, 0], 0.3 + melody - melody.mean(), atol=1e-5)
    speech = np.repeat([True, True, False, True, True], counts)
    assert np.allclose(result[~speech, 2], -0.5)                                # a pause keeps the model's level
    assert float(result[speech, 2].mean()) == pytest.approx(-0.5, abs=1e-5)
    assert np.allclose(np.diff(result[:20, 2]), np.diff(measured[:20, 2]) / 2, atol=1e-5)
    flat = borrowed_prosody(own, measured, counts, symbols, pitch_range=0.0, pitch_shift=0.1, loudness=0.0)
    assert np.allclose(flat[:, 0], 0.4) and np.allclose(flat[:, 2], -0.5)
    measured[:, 1] = 0
    with pytest.raises(ValueError, match="no voice"):
        borrowed_prosody(own, measured, counts, symbols)


# --- the whole way ------------------------------------------------------------------------------------

def test_dub_has_the_length_and_the_pitch_of_the_recording(model, vocoder, recording):
    spoken = phonemize("так, так")
    result = dub(model, spoken, "Borys", recording)
    assert result.samples.dtype == np.float32 and len(result.samples) == len(recording)
    assert len(result.counts) == len(spoken) and sum(result.counts) == -(-len(recording) // SHIFT)
    curve = result.prosody[:, 0][15:55]                                       # an octave a second, whatever the register
    assert np.polyfit(np.arange(40) * SHIFT / RATE, curve, 1)[0] == pytest.approx(np.log(2), rel=0.1)
    assert np.array_equal(result.samples, dub(model, spoken, "Borys", recording).samples)
    again = dub(model, spoken, "Borys", recording, vocoder, counts=result.counts)
    assert len(again.samples) == len(recording) and again.cost is None and not again.doubtful
    assert np.allclose(again.prosody, result.prosody)


def test_render_without_a_recording_is_the_model_itself(model):
    spoken = phonemize("так, так")
    wave, counts, _ = render(model, spoken, "Anna")
    expected, _, diagnostics = model(torch.tensor([spoken.ids]), torch.tensor([spoken.stress]),
                                     torch.tensor([len(spoken)]), torch.tensor([0]))
    assert counts == diagnostics.frame_counts[0].tolist()
    assert np.allclose(wave, expected[0].numpy(), atol=1e-5)


def test_the_vocoder_gets_the_spectrogram_it_was_trained_on(vocoder, monkeypatch):
    torchaudio = pytest.importorskip("torchaudio")
    wave = np.random.default_rng(0).normal(0, 0.1, 10 * SHIFT).astype(np.float32)
    seen = {}
    monkeypatch.setattr(vocoder.wave_stage, "render", lambda mel: seen.setdefault("mel", mel)[:, 0])
    revoice(vocoder, wave)
    trained = torchaudio.transforms.MelSpectrogram(RATE, 1024, hop_length=SHIFT, n_mels=100, center=True, power=1)
    assert torch.allclose(seen["mel"].T, trained(torch.from_numpy(wave)).clamp(min=1e-7).log(), atol=1e-3)


def test_what_cannot_be_dubbed(model, vocoder, recording):
    spoken = phonemize("так, так")
    with pytest.raises(ValueError, match="source-filter"):
        dub(vocoder, spoken, "Anna", recording)
    with pytest.raises(ValueError, match="neural"):
        dub(model, spoken, "Anna", recording, model)
    with pytest.raises(ValueError, match="no voice"):
        dub(model, spoken, "Anna", np.zeros(20000, dtype=np.float32))
    with pytest.raises(ValueError, match="empty"):
        dub(model, spoken, "Anna", np.zeros(0, dtype=np.float32))
    with pytest.raises(ValueError, match="Anna, Borys"):
        dub(model, spoken, "Nobody", recording)
    with pytest.raises(ValueError, match="do not fit"):
        dub(model, spoken, "Anna", recording, counts=[1] * len(spoken))
    with pytest.raises(TooManyFrames, match="shorter stretch"):
        dub(model, spoken, "Anna", np.zeros(3001 * SHIFT, dtype=np.float32))


# --- files and the command ------------------------------------------------------------------------------

def test_reading_a_stretch_of_a_stereo_file(tmp_path):
    soundfile = pytest.importorskip("soundfile")
    left = np.linspace(-0.5, 0.5, 48000, dtype=np.float32)
    soundfile.write(tmp_path / "a.wav", np.stack([left, np.zeros_like(left)], axis=1), RATE, subtype="FLOAT")
    assert np.allclose(read_reference(tmp_path / "a.wav", RATE, 0.5, 1.0), left[12000:24000] / 2)
    assert len(read_reference(tmp_path / "a.wav", 12000)) == 24000
    for start, stop in ((-1, None), (1, 1), (3, None)):
        with pytest.raises(ValueError):
            read_reference(tmp_path / "a.wav", RATE, start, stop)


def test_dub_command(model, vocoder, recording, tmp_path, capsys, monkeypatch):
    soundfile = pytest.importorskip("soundfile")
    write_container(tmp_path / "sf.pt", model)
    write_container(tmp_path / "neural.pt", vocoder)
    soundfile.write(tmp_path / "in.wav", recording, RATE, subtype="FLOAT")
    output = tmp_path / "new" / "out.wav"
    command = ["dub", "--checkpoint", str(tmp_path / "sf.pt"), "--vocoder", str(tmp_path / "neural.pt"),
               "--reference", str(tmp_path / "in.wav"), "--voice", "Borys", "--text", "Так, так"]
    monkeypatch.setattr(module, "DOUBTFUL_COST", 0.0)
    assert cli.main(command + ["--output", str(output)]) == 0
    captured = capsys.readouterr()
    assert "voice Borys" in captured.out and "Warning" in captured.err
    assert soundfile.info(str(output)).frames == len(recording)
    assert cli.main(command + ["--output", str(tmp_path / "no.wav"), "--start", "9"]) == 1
    assert "No file was written" in capsys.readouterr().err and not (tmp_path / "no.wav").exists()
