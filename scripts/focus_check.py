"""Does the model stress the starred word? The same sentence is spoken with the logical stress on every word in turn.

    python scripts/focus_check.py inference.pt OUT [--strength 1.5]

Writes one sound file per voice, sentence and stressed word (and one without logical stress), and prints how much
higher, louder and longer the stressed vowel of the starred word is than the same vowel in the version without
logical stress. A model that has learned the marks shows clearly positive values; around zero it ignores them.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf

from liltts.checkpoint import load_checkpoint
from liltts.speak import MARKED_FOCUS_STRENGTH, limit_peak, synthesize
from liltts.text import VOWEL_IDS, phonemize_with_focus

SENTENCES = ("Мая сястра ўчора купіла новую машыну.", "Заўтра мы паедзем у вёску да бабулі.",
             "Гэты хлопец добра ведае беларускую мову.")
SEMITONES, DECIBELS = 12 / np.log(2), 20 / np.log(10)


def vowel_cues(model, phonemes, focus, info):
    """(pitch in semitones, loudness in dB, length in frames) of the first stressed vowel inside the marks."""
    counts = info.frame_counts[0].cpu().numpy()
    ends = np.cumsum(counts)
    prosody = info.prosody[0].float().cpu().numpy()
    for i, (symbol, stress, mark) in enumerate(zip(phonemes.ids, phonemes.stress, focus)):
        if mark and stress and symbol in VOWEL_IDS:
            part = prosody[ends[i] - counts[i]:ends[i]]
            return np.array([part[:, 0].mean() * SEMITONES, part[:, 2].mean() * model.config.energy_divisor * DECIBELS,
                             counts[i]])
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--strength", type=float, default=MARKED_FOCUS_STRENGTH)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    model = load_checkpoint(args.checkpoint, args.device)
    if not model.has_focus:
        raise SystemExit("this model has no focus stage: it cannot place logical stress")
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for voice in model.config.voice_names:
        for number, sentence in enumerate(SENTENCES, 1):
            def say(name, text, marks=None):
                phonemes, focus = phonemize_with_focus(text)
                wave, info = synthesize(model, phonemes, voice, focus=marks or focus or [0] * len(phonemes),
                                        focus_strength=args.strength)
                sf.write(args.output / f"{voice.lower()}_{number}_{name}.wav", limit_peak(wave),
                         model.config.sampling_rate_hz)
                return phonemes, focus, info

            _, _, neutral = say("0_none", sentence)
            for place, word in enumerate(re.finditer(r"\w+", sentence), 1):
                starred = f"{sentence[:word.start()]}*{word.group()}*{sentence[word.end():]}"
                phonemes, focus, info = say(f"{place}_{word.group().lower()}", starred)
                own, usual = (vowel_cues(model, phonemes, focus, x) for x in (info, neutral))
                if own is None:         # a word without lexical stress
                    continue
                rows.append({"voice": voice, "text": starred, "pitch_st": round(float(own[0] - usual[0]), 2),
                             "loudness_db": round(float(own[1] - usual[1]), 2),
                             "length_ratio": round(float(own[2] / usual[2]), 2)})
                print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    summary = {}
    for voice in model.config.voice_names:
        own = [row for row in rows if row["voice"] == voice]
        summary[voice] = {key: round(float(np.mean([row[key] for row in own])), 2)
                          for key in ("pitch_st", "loudness_db", "length_ratio")}
        summary[voice]["raised_words"] = f"{sum(row['pitch_st'] > 1 for row in own)}/{len(own)}"
        print(voice, json.dumps(summary[voice]), flush=True)
    (args.output / "focus_check.json").write_text(json.dumps({"summary": summary, "words": rows}, ensure_ascii=False,
                                                             indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
