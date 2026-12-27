"""Speaking a translation in the manner of a recording (src/liltts/dub_phrases.py)."""

import numpy as np
import pytest
import torch

pytest.importorskip("librosa")

from liltts import cli
from liltts.checkpoint import write_container
from liltts.dub_phrases import (EDGE_FRAMES, SEMITONE, adapted_prosody, dub_phrases, find_phrases, fit_length,
                                root_level, scale_counts, split_phrases)
from liltts.text import phonemize
from test_dub import RATE, SHIFT, build, ids


def flags(*runs):
    """Silent flags from (frames, silent) runs."""
    return np.concatenate([np.full(frames, bool(quiet)) for frames, quiet in runs])


def tone(hertz, seconds, loudness):
    time = np.arange(round(seconds * RATE)) / RATE
    return loudness * sum(np.sin(2 * np.pi * n * hertz * time) / n for n in range(1, 8))


@pytest.fixture(scope="module")
def model():
    return build()


@pytest.fixture(scope="module")
def recording():
    """Two phrases: the second is five semitones higher and 6 dB quieter."""
    pause = np.zeros(RATE // 2)
    return np.concatenate([pause, tone(150, 1.0, 0.2), pause, tone(150 * 2 ** (5 / 12), 1.0, 0.1), pause]).astype(np.float32)


# --- phrases and their places ------------------------------------------------------------------------

def test_phrases_are_lines_or_sentences():
    assert split_phrases("Добры дзень\n\n - \nЯк справы?") == ["Добры дзень.", "Як справы?"]
    assert split_phrases("Добры дзень. Як справы?") == ["Добры дзень.", "Як справы?"]
    assert split_phrases(" \n ...") == []


def test_the_longest_pauses_divide_the_recording():
    silent = flags((10, 1), (40, 0), (15, 1), (30, 0), (60, 1), (2, 0), (20, 1), (50, 0), (5, 1))
    assert find_phrases(silent, 2) == ([(10, 95), (177, 227)], False)           # the click of two frames is not speech
    assert find_phrases(silent, 3) == ([(10, 50), (65, 95), (177, 227)], False)
    assert find_phrases(silent, 1) == ([(10, 227)], True)                       # a long pause was left inside
    with pytest.raises(ValueError, match="only 3"):
        find_phrases(silent, 4)
    with pytest.raises(ValueError, match="no voice"):
        find_phrases(np.ones(50, dtype=bool), 1)
    assert find_phrases(flags((40, 0), (30, 1), (40, 0), (28, 1), (40, 0)), 2)[1]       # two pauses alike


def test_length_of_a_phrase():
    assert fit_length(110, 100, 150) == 100
    assert fit_length(150, 100, 150) == 120         # hurried by a quarter, into the pause
    assert fit_length(250, 100, 150) == 150         # hurried more: the next phrase comes
    assert fit_length(250, 100, 90) == 100
    assert fit_length(40, 100, 150) == 50           # slowed by a quarter, then silence


@pytest.mark.parametrize("frames", [5, 6, 17, 90])
def test_counts_are_stretched(frames):
    symbols = ids("<bos> t a <sp> k a . <eos>")
    counts = scale_counts(symbols, [20, 1, 9, 6, 1, 14, 3, 12], frames) if frames > 5 else \
        scale_counts(symbols, [20, 1, 9, 0, 1, 14, 3, 12], frames)
    assert counts[0] == counts[-1] == EDGE_FRAMES and counts[-2] == 0
    assert sum(counts[1:6]) == frames and min(counts[k] for k in (1, 2, 4, 5)) >= 1
    with pytest.raises(ValueError, match="too short"):
        scale_counts(symbols, [20, 1, 9, 6, 1, 14, 3, 12], 3)


# --- the melody ------------------------------------------------------------------------------------------

def test_the_melody_is_moved_widened_and_ended():
    symbols, stress, counts = ids("<bos> t a k a <eos>"), [0, 0, 1, 0, 0, 0], [10, 10, 20, 10, 30, 10]
    own = torch.zeros(90, 3)
    own[:, 0], own[10:80, 1] = torch.linspace(0.2, -0.2, 90), 1.0
    own[:10, 1] = own[80:, 1] = -1.0
    plain, moved = adapted_prosody(own, symbols, stress, counts, 0.5, 2.0, None)
    assert moved == 0.0 and float(plain[10:80, 0].mean()) == pytest.approx(0.5, abs=1e-5)
    assert np.allclose(np.diff(plain[:, 0]), 2 * np.diff(own[:, 0]), atol=1e-5)
    ended, moved = adapted_prosody(own, symbols, stress, counts, 0.5, 1.0, 0.1)
    assert float(ended[72:80, 0].mean()) == pytest.approx(0.6, abs=0.01) and moved > 0
    same, _ = adapted_prosody(own, symbols, stress, counts, 0.5, 1.0, None)
    assert np.allclose(ended[:20], same[:20], atol=1e-6)                         # before the last stressed vowel
    assert adapted_prosody(own, symbols, stress, counts, 0.5, 1.0, 9.0)[1] == pytest.approx(6.0)
    assert np.allclose(ended[:, 1:], own[:, 1:])


# --- the whole way ------------------------------------------------------------------------------------------

def test_phrases_take_place_height_and_loudness(model, recording):
    result = dub_phrases(model, [phonemize("Так, так."), phonemize("Дзе ты?")], "Borys", recording)
    first, second = result.phrases
    assert len(result.samples) == len(recording) and result.samples.dtype == np.float32 and not result.unsure
    assert first.start == pytest.approx(0.5, abs=0.03) and second.start == pytest.approx(2.0, abs=0.03)
    assert second.register - first.register == pytest.approx(5, abs=0.3)
    assert second.loudness - first.loudness == pytest.approx(-6, abs=0.3)
    heard = [root_level(result.samples[round(p.start / SHIFT * RATE) * SHIFT:][:round(p.spoken * RATE)]) for p in (first, second)]
    assert (heard[1] - heard[0]) / np.log(10) * 20 == pytest.approx(-6, abs=0.8)
    assert not result.samples[round(1.7 * RATE):round(1.8 * RATE)].any()         # the pause is silent
    higher = dub_phrases(model, [phonemize("Так."), phonemize("Дзе ты?")], "Borys", recording, pitch_shift=SEMITONE)
    assert len(higher.samples) == len(recording)


def test_a_long_translation_is_reported(model, recording):
    long = phonemize("Гэта надта доўгі сказ для такога кароткага месца ў запісе, і ён ніяк туды не ўлезе.")
    assert dub_phrases(model, [long, phonemize("Так.")], "Anna", recording).phrases[0].crowded


def test_what_cannot_be_spoken(model, recording):
    spoken = phonemize("Так.")
    for phrases, reference, message in (([], recording, "no phrases"), ([spoken] * 3, recording, "only 2"),
                                        ([spoken], np.zeros(RATE), "no voice"), ([spoken], np.zeros(0), "no voice")):
        with pytest.raises(ValueError, match=message):
            dub_phrases(model, phrases, "Anna", reference)
    with pytest.raises(ValueError, match="neural"):
        dub_phrases(model, [spoken], "Anna", recording, model)


def test_phrases_command(model, recording, tmp_path, capsys):
    soundfile = pytest.importorskip("soundfile")
    write_container(tmp_path / "sf.pt", model)
    soundfile.write(tmp_path / "in.wav", recording, RATE, subtype="FLOAT")
    (tmp_path / "text.txt").write_text("Так, так\nДзе ты?\n", encoding="utf-8")
    command = ["dub", "--phrases", "--checkpoint", str(tmp_path / "sf.pt"), "--reference", str(tmp_path / "in.wav"),
               "--output", str(tmp_path / "out.wav")]
    assert cli.main(command + ["--text-file", str(tmp_path / "text.txt")]) == 0
    assert capsys.readouterr().out.count("tempo") == 2
    assert soundfile.info(str(tmp_path / "out.wav")).frames == len(recording)
    assert cli.main(command + ["--text", "Так. Не. Дзе?"]) == 1
    assert "only 2" in capsys.readouterr().err
