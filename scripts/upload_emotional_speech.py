"""Recordings of the emotional dataset -> the Modal volume, for the emotion_* stages of train_modal.py.

    python scripts/upload_emotional_speech.py D:/Projekts/BE_emotional_dataset/dataset

Nothing is written to this computer: the recordings are packed (FLAC, lossless) in memory and sent part by part.
The volume gets raw/part-NN.tar, raw/{train,validation,test}.jsonl, raw/styles.json and raw/config.json:
the configuration of the released model with the new voices and the tags added after what it has. Lines of the plain
tag are trained without a tag. Every voice holds out the same lines, because the voices read the same texts.
"""

import argparse
import csv
import io
import json
import random
import tarfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VOLUME, TARGET = "small-be-tts-good", "/small_be_tts_good/emotion/raw"
VOICES = ("pl-pl-tutor-5", "uk-ua-advisor-2")
PLAIN, VOICELESS = "neutral", ("whispers",)


def build(rows, voices, base, heldout=4, seed=20261228):
    """({split: manifest rows}, {row id: tag}, configuration) for the metadata rows of the dataset."""
    rows = [r for r in rows if r["voice"] in voices]
    missing = set(voices) - {r["voice"] for r in rows}
    if missing:
        raise ValueError(f"no recordings of {sorted(missing)}")
    by_tag = defaultdict(set)
    for r in rows:
        by_tag[r["tag"]].add(r["id"])
    generator, home = random.Random(seed), {}
    for tag in sorted(by_tag):
        ids = sorted(by_tag[tag])
        generator.shuffle(ids)
        home.update({i: "validation" for i in ids[:heldout]}, **{i: "test" for i in ids[heldout:2 * heldout]})
    splits, styles, text_home = {"train": [], "validation": [], "test": []}, {}, {}
    for r in sorted(rows, key=lambda r: (r["id"], r["voice"])):
        split, name = home.get(r["id"], "train"), f"{r['id']}@{r['voice']}"
        if text_home.setdefault(r["text"], split) != split:
            raise ValueError(f"the text of {name} lies in two splits")
        splits[split].append({"id": name, "audio": f"audio/{name}.flac", "text": r["text"], "voice_id": r["voice"],
                              "split": split})
        if r["tag"] != PLAIN:
            styles[name] = r["tag"]
    if set(voices) & set(base["voice_names"]) or base.get("style_names"):
        raise ValueError("the base configuration has these voices or style tags already")
    tags = sorted(set(by_tag) - {PLAIN})
    config = {**base, "voice_names": list(base["voice_names"]) + list(voices), "style_names": tags,
              "voiceless_style_names": [t for t in VOICELESS if t in tags], "style_film": True}      # as in liltts v2
    return splits, styles, config


def flac(path):
    import soundfile

    samples, rate = soundfile.read(path, dtype="int16")
    out = io.BytesIO()
    soundfile.write(out, samples, rate, format="FLAC", subtype="PCM_16")
    return out.getvalue()


def packed(items, pool):
    """A tar file in memory with (name, source path) items as FLAC."""
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w") as tar:
        for (name, _), blob in zip(items, pool.map(flac, [source for _, source in items])):
            entry = tarfile.TarInfo(name)
            entry.size = len(blob)
            tar.addfile(entry, io.BytesIO(blob))
    out.seek(0)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path, help="folder with metadata.csv and audio/")
    parser.add_argument("--part-size", type=int, default=1500, help="recordings per part")
    args = parser.parse_args()
    import modal

    with open(args.dataset / "metadata.csv", encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    base = json.loads((ROOT / "config_be_focus.json").read_text(encoding="utf-8"))
    splits, styles, config = build(rows, VOICES, base)
    files = {f"audio/{r['id']}@{r['voice']}.flac": args.dataset / r["file_name"] for r in rows if r["voice"] in VOICES}
    lost = [str(p) for p in files.values() if not p.is_file()]
    if lost:
        raise SystemExit(f"{len(lost)} recordings are missing, for instance {lost[0]}")
    volume = modal.Volume.from_name(VOLUME)
    items = list(files.items())
    parts = [items[n:n + args.part_size] for n in range(0, len(items), args.part_size)]
    with ThreadPoolExecutor(6) as pool:
        for number, part in enumerate(parts):
            blob = packed(part, pool)
            size = blob.getbuffer().nbytes
            with volume.batch_upload(force=True) as batch:
                batch.put_file(blob, f"{TARGET}/part-{number:02d}.tar")
            print(f"part {number + 1}/{len(parts)}: {len(part)} recordings, {size / 1e6:.0f} MB", flush=True)
    texts = {f"{name}.jsonl": "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part) for name, part in splits.items()}
    texts["styles.json"] = json.dumps(styles, indent=0)
    texts["config.json"] = json.dumps(config, indent=2) + "\n"
    texts["complete.json"] = json.dumps({"parts": len(parts), "recordings": len(items)})     # read by emotion_prepare
    with volume.batch_upload(force=True) as batch:
        for name, text in texts.items():
            batch.put_file(io.BytesIO(text.encode("utf-8")), f"{TARGET}/{name}")
    print({name: len(part) for name, part in splits.items()}, "tags:", len(config["style_names"]))


if __name__ == "__main__":
    main()
