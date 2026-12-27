"""The focus word of every sentence, read off the recordings -> JSON for ``liltts train --focus``.

    python scripts/build_focus_labels.py --annotations data/emotion/annotations --output data/emotion/focus.json

The focus word of a sentence is the word whose stressed vowel is highest in the recording (mean pitch over the
vowel's voiced frames; an unstressed word is judged by its highest vowel). A sentence needs two words with a
measurable vowel, otherwise it gets no focus word. Output: {utterance id: [[first token, stop token], ...]}.

``--method prominence`` corrects for the fall of pitch along a sentence, which makes the highest word too often the
first one. The pitch, loudness and length of every stressed vowel are compared with what the same voice does on
average with that vowel, before a pause or not, and in part (``--place-share``) at that place of a sentence; the focus word is the one that stands out most over all three.
A sentence without a clear winner gets no focus word, and neither do words without lexical stress.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from liltts.dataset import clean_pitch
from liltts.text import SOUNDING_IDS, VOWEL_IDS, sentence_words

CUES = ("pitch", "loudness", "length")
CUE_WEIGHTS = (1.0, 0.6, 0.6)
MIN_SCORE = 0.8         # how far the focus word stands out, in standard deviations of the score
PLACE_SHARE = 0.5       # the part of the usual effect of the place in the sentence that is taken out. By ear (60 clips of
                        # this corpus) a full correction marks too many late words that nobody hears as stressed.
MIN_LEAD = 0.4          # its lead over the second best word of the sentence


def focus_words(tokens, stress, durations, pitch, voiced):
    ends, total = [], 0
    for d in durations:
        total += d
        ends.append(total)
    spans = []
    for words in sentence_words(tokens):
        heights = []
        for a, b in words:
            best = None
            for i in range(a, b):
                if tokens[i] not in VOWEL_IDS:
                    continue
                start, stop = ends[i] - durations[i], ends[i]
                sung = voiced[start:stop]
                if int(sung.sum()) < 2:
                    continue
                value = float(pitch[start:stop][sung].mean())
                if stress[i]:
                    best = value
                    break
                best = value if best is None else max(best, value)
            heights.append(best)
        known = [(h, i) for i, h in enumerate(heights) if h is not None]
        if len(known) >= 2:
            spans.append(list(words[max(known)[1]]))
    return spans


def measure_words(row, prosody):
    """One record for every stressed word with a voiced stressed vowel, in the order of the text."""
    tokens, stress, durations = row["tokens"], row["stress"], row["durations"]
    ends = np.cumsum(durations)
    curve, reliable = clean_pitch(prosody[:, 0], prosody[:, 1])
    reliable = reliable > 0.5
    sounds = [d for n, d in zip(tokens, durations) if n in SOUNDING_IDS]
    pace = float(np.mean(np.log(sounds)))
    found = []
    for number, words in enumerate(sentence_words(tokens)):
        for place, (a, b) in enumerate(words):
            best = None
            for i in range(a, b):       # a span joined by a shared long consonant holds two stressed vowels
                if tokens[i] not in VOWEL_IDS or not stress[i]:
                    continue
                part = slice(ends[i] - durations[i], ends[i])
                if reliable[part].sum() < 2:
                    continue
                cues = (float(curve[part][reliable[part]].mean()), float(prosody[part, 2].mean()),
                        float(np.log(durations[i])) - pace)
                if best is None or cues[0] > best[1][0]:
                    best = i, cues
            if best is None:
                continue
            i, cues = best
            after = tokens[b:b + 1]
            # A pause or a mark after the word: phrase ends are lengthened and carry their own tone.
            closes = place == len(words) - 1 or bool(b < len(tokens) and (durations[b] > 0 or after[0] != 3))
            before = place == 0 or bool(durations[a - 1] > 0 or tokens[a - 1] != 3)
            found.append({"sentence": number, "span": [a, b], "place": place, "words": len(words), "cues": cues,
                          "vowel": tokens[i], "closes": closes, "opens": before, "last_vowel": not any(
                              n in VOWEL_IDS for n in tokens[i + 1:b]),
                          "mark": next((n for n in tokens[b:] if n not in SOUNDING_IDS and n != 3), 0)
                          if place == len(words) - 1 else 0})
    return found


PLACE_COLUMNS = 7       # the first columns of ``expected_features``


def expected_features(words):
    """What the usual height, loudness and length of a stressed vowel depend on, apart from its importance."""
    vowels, marks = sorted({w["vowel"] for w in words}), sorted({w["mark"] for w in words} - {0})
    rows = []
    for w in words:
        along = w["place"] / max(w["words"] - 1, 1)
        rows.append([along, along ** 2, 1 / (w["place"] + 1), 1 / (w["words"] - w["place"]), np.log(w["words"]),
                     w["place"] == 0, w["place"] == w["words"] - 1, w["closes"], w["opens"],
                     w["closes"] and w["last_vowel"], w["last_vowel"]]
                    + [w["vowel"] == v for v in vowels] + [w["mark"] == m for m in marks])
    return np.array(rows, dtype=np.float64)


def score_words(measured, voices, place_share=PLACE_SHARE):
    """Set ``z`` (one value per cue) and ``score`` on the words; ``measured`` and ``voices`` are keyed by row id."""
    for voice in sorted(set(voices.values())):
        words, group = [], []
        for key, found in measured.items():
            if voices[key] == voice:
                for w in found:
                    words.append(w)
                    group.append((key, w["sentence"]))
        if not words:
            continue
        _, group = np.unique(np.array([f"{k}\0{n}" for k, n in group]), return_inverse=True)
        size = np.bincount(group)

        def centred(values):        # the level of the whole sentence says nothing about its words
            means = np.stack([np.bincount(group, column) for column in values.T], 1) / size[:, None]
            return values - means[group]

        x, y = centred(expected_features(words)), centred(np.array([w["cues"] for w in words]))
        fit = np.linalg.solve(x.T @ x + 1e-3 * len(x) * np.eye(x.shape[1]), x.T @ y)
        fit[:PLACE_COLUMNS] *= place_share
        rest = y - x @ fit
        z = np.clip(rest / np.maximum(rest.std(0), 1e-6), -4, 4)
        score = z @ np.array(CUE_WEIGHTS)
        score = score / max(score.std(), 1e-6)
        for w, cues, value in zip(words, z, score):
            w["z"], w["score"] = cues.tolist(), float(value)


def prominent_words(found, min_score=MIN_SCORE, min_lead=MIN_LEAD):
    """[(word record, lead over the second)] of the sentences of one row that have a clear focus word."""
    chosen = []
    for number in sorted({w["sentence"] for w in found}):
        ranked = sorted((w for w in found if w["sentence"] == number), key=lambda w: -w["score"])
        if len(ranked) < 2:
            continue
        lead = ranked[0]["score"] - ranked[1]["score"]
        if ranked[0]["score"] >= min_score and lead >= min_lead:
            chosen.append((ranked[0], lead))
    return chosen


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--annotations", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--method", choices=("highest", "prominence"), default="highest")
    p.add_argument("--min-score", type=float, default=MIN_SCORE, help="prominence: smallest score of a focus word")
    p.add_argument("--min-lead", type=float, default=MIN_LEAD, help="prominence: smallest lead over the second word")
    p.add_argument("--place-share", type=float, default=PLACE_SHARE,
                   help="prominence: 0 ignores the fall of pitch along a sentence, 1 takes all of it out")
    args = p.parse_args()
    root = Path(json.loads((args.annotations / "annotations.json").read_text())["acoustic_root"])
    labels, count, measured, voices = {}, Counter(), {}, {}
    for split in ("train", "validation", "test"):
        path = args.annotations / f"{split}.jsonl"
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").split("\n"):
            if not line.strip():
                continue
            row = json.loads(line)
            prosody = torch.load(root / row["path"], map_location="cpu", weights_only=True)["prosody"]
            if args.method == "prominence":
                measured[row["id"]], voices[row["id"]] = measure_words(row, prosody.float().numpy()), row["speaker"]
                spans = []
            else:
                spans = focus_words(row["tokens"], row["stress"], row["durations"], prosody[:, 0], prosody[:, 1] > 0.5)
            labels[row["id"]] = spans
            count["utterances"] += 1
            count["sentences"] += len(sentence_words(row["tokens"]))
            count["with a focus word"] += len(spans)
    if args.method == "prominence":
        score_words(measured, voices, args.place_share)
        for key, found in measured.items():
            labels[key] = [w["span"] for w, _ in prominent_words(found, args.min_score, args.min_lead)]
            count["with a focus word"] += len(labels[key])
    args.output.write_text(json.dumps(labels), encoding="utf-8")
    print(dict(count))


if __name__ == "__main__":
    main()
