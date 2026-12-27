"""The focus labels of ``scripts/build_focus_labels.py --method prominence``."""

import runpy
from pathlib import Path

import numpy as np

from liltts.text import SOUNDING_IDS, VOWEL_IDS, phonemize, sentence_words

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_prominence_does_not_mistake_the_fall_of_pitch_for_focus():
    tool = runpy.run_path(str(SCRIPTS / "build_focus_labels.py"))
    spoken = phonemize("Ма́ма мы́ла ра́му до́ма", auto_stress=False)
    tokens, stress = spoken.ids, spoken.stress
    words = sentence_words(tokens)[0]
    durations = [6 if n in SOUNDING_IDS else 0 for n in tokens]
    ends = np.cumsum(durations)
    row = {"tokens": tokens, "stress": stress, "durations": durations}
    noise = np.random.default_rng(0)
    measured, wanted = {}, {}
    for key in range(200):
        raised = key % 5            # 4: a flat reading without a focus word
        prosody = np.zeros((int(ends[-1]), 3), dtype=np.float32)
        for number, (first, stop) in enumerate(words):
            for i in range(first, stop):
                part = slice(ends[i] - durations[i], ends[i])
                prosody[part, 1] = 1
                prosody[part, 0] = 0.6 - 0.2 * number + 0.15 * (number == raised) + noise.normal(0, 0.005)
                prosody[part, 2] = -3 - 0.2 * number + 0.3 * (number == raised) + noise.normal(0, 0.01)
        measured[key] = tool["measure_words"](row, prosody)
        wanted[key] = [list(words[raised])] if raised < 4 else []
    tool["score_words"](measured, {key: "V" for key in measured}, place_share=1.0)
    chosen = {key: [w["span"] for w, _ in tool["prominent_words"](found)] for key, found in measured.items()}
    assert chosen == wanted
    # Without the correction the fall of pitch hides a raised last word.
    tool["score_words"](measured, {key: "V" for key in measured}, place_share=0.0)
    assert all([w["span"] for w, _ in tool["prominent_words"](measured[key])] != wanted[key] for key in (3, 8, 13))
