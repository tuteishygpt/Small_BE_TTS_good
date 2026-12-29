"""End-to-end Modal pipeline for training Belarusian liltts v2 with BelG2P.

Datasets:
    - MALE1   : archivartaunik/kirori250k (private HF repo: metadata.csv +
                audio_part_0001..0010, 223,652 clips, 24 kHz mono PCM_16, @DonarKir)
    - FEMALE1 : read-only import of FEMALE1 clips from existing Modal volume
                `tiny-voca-be-advanced` (fosters/viktar_prau_dzin + ivan_ptashnikau)

Vocoder:
    - Compact Vocos 384x8 trained from scratch (~16.63M total parameters).

Before running `prepare` on the private HF repo, create the Modal secret once:
    modal secret create huggingface-secret HF_TOKEN=hf_YOUR_TOKEN

Stages:
    1. prepare         (CPU)   - download kirori250k + read FEMALE1 from old volume ->
                                 liltts prepare -> pack features.tar on Modal Volume
    2. annotate        (A10G)  - BelG2P + Mode B wav2vec2-lv-60 alignment ->
                                 filter len(tokens)<=512 -> pack vocoder_data/audio.int16
    3. train_acoustic  (H100)  - Looped Transformer v2 (--lazy-read, --oversample FEMALE1, --bf16)
    4. train_vocoder   (H100)  - Compact Vocos 384x8 from scratch
    5. train_head      (H100)  - L1 MelStage (256x4, --head-prosody own, --no-warmup, --bf16)
    6. train_flow      (H100)  - SmallFlowDecoder (~2.58M ConvNeXt, --small, --no-warmup, --bf16)
    7. finetune_gen    (H100)  - Vocos 384x8 GAN fine-tune on frozen SmallFlow (--mrd 0.5)
    8. export          (CPU)   - attach generator, generate sample WAVs, export model.onnx

Usage:
    # Default: ~20 h of kirori250k (MALE1) + ~5 h FEMALE1 from tiny-voca-be-advanced
    modal run --detach train_modal.py --stage prepare
    # Override hour cap (e.g. 15 h or 30 h; 0 = unlimited):
    modal run --detach train_modal.py --stage prepare --max-male-hours 20

    modal run --detach train_modal.py --stage annotate
    modal run --detach train_modal.py --stage train_acoustic --acoustic-steps 60000 --female-oversample 4
    modal run --detach train_modal.py --stage train_vocoder --vocoder-steps 250000
    modal run --detach train_modal.py --stage train_head --head-steps 15000
    modal run --detach train_modal.py --stage train_flow --flow-steps 40000
    modal run --detach train_modal.py --stage finetune_gen --gan-steps 15000
    modal run train_modal.py --stage export

    # Logical stress (*word*), continued from the finished model of runs/acoustic. Nothing of that model is
    # overwritten: runs go to runs/*-focus, results to /small_be_tts_good/focus. Listen after focus_samples
    # before paying for the generator stages.
    # focus_head and focus_flow start from the released parts and train on bent pitch (scripts/bent_pitch.py)
    modal run train_modal.py --stage focus_bench        # optional: A10, L40S and H100, about 400 steps each
    modal run --detach train_modal.py --stage focus_acoustic
    modal run train_modal.py --stage focus_samples
    modal run --detach train_modal.py --stage focus_head
    modal run --detach train_modal.py --stage focus_flow
    modal run --detach train_modal.py --stage focus_gan
    modal run train_modal.py --stage focus_export

    # Emotions: two new voices with style tags, continued from runs/acoustic-focus. A part of the old
    # voices is mixed in, so that the model keeps them; the released model is not overwritten (data in /small_be_tts_good/emotion, run acoustic-emotion).
    python scripts/upload_emotional_speech.py PATH/TO/dataset
    modal run --detach train_modal.py --stage emotion_prepare
    modal run --detach train_modal.py --stage emotion_annotate
    modal run train_modal.py --stage emotion_trial      # some steps on L40S and H100, nothing is kept
    modal run --detach train_modal.py --stage emotion_acoustic

    modal volume get small-be-tts-good /small_be_tts_good/model.onnx ./model.onnx
    modal volume get small-be-tts-good /small_be_tts_good/model.json ./model.json
"""

from __future__ import annotations

import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import threading
import time

import modal

APP_NAME = "small-be-tts-good"
VOLUME_NAME = "small-be-tts-good"
SRC_VOLUME_NAME = "tiny-voca-be-advanced"
PROJECT_NAME = "small_be_tts_good"
SRC_PROJECT_NAME = "tiny_voca_be_advanced"

KIRORI_REPO = "archivartaunik/kirori250k"
KIRORI_ALL_PARTS = tuple(range(1, 11))  # audio_part_0001 .. audio_part_0010
HF_SECRET_NAME = "huggingface-secret"

VOL_MOUNT = Path("/vol")
VOL_WORK = VOL_MOUNT / PROJECT_NAME
SRC_VOL_MOUNT = Path("/src_vol")
SRC_VOL_WORK = SRC_VOL_MOUNT / SRC_PROJECT_NAME
LOCAL_WORK = Path("/tmp") / PROJECT_NAME
LOCAL_BELG2P_CACHE_POSIX = f"/tmp/{PROJECT_NAME}/belg2p_cache.jsonl"
FEATURES_TAR = VOL_WORK / "features.tar"

REPO_ROOT = Path(__file__).resolve().parent
REMOTE_CONFIG_PATH = PurePosixPath("/opt/liltts-be/config_be.json")
FOCUS_CONFIG_PATH = PurePosixPath("/opt/liltts-be/config_be_focus.json")

# Texts with numbers, abbreviations or acronyms ("15", "руб.", "ЗША") are skipped by `prepare` and listed in
# needs_normalization.jsonl on the volume. True: Gemini writes them out in words instead.
# THIS SENDS THESE TEXTS TO GOOGLE. It needs the key first:
#     modal secret create gemini-api-key GEMINI_API_KEY=...
NORMALIZE_WITH_GEMINI = False

# Logical stress: labels made by scripts/build_focus_labels.py --method prominence, sent from this computer.
FOCUS_LABELS = REPO_ROOT / "data" / "focus" / "focus.json"
FOCUS_SUFFIX = "-focus"
FOCUS_OUTPUT = "focus"

# Emotions: the voices and tags come with the data of scripts/upload_emotional_speech.py.
EMOTION_RUN, EMOTION_BASE_RUN = "acoustic-emotion", "acoustic" + FOCUS_SUFFIX
EMOTION_HEAD_RUN, EMOTION_BASE_HEAD = "head-emotion", "head-focus"
EMOTION_FLOW_RUN, EMOTION_VOCODER_RUN, EMOTION_GAN_RUN = "flow-emotion", "vocoder-emotion", "vocoder_gan-emotion"
EMOTION_VOICES = ("pl-pl-tutor-5", "uk-ua-advisor-2")
EMOTION_DONORS = "FEMALE1,MALE1"        # the old voice each new one starts from
EMOTION_OLD_HOURS = 3.0                 # of every old voice, spoken without a tag
EMOTION_OLD_HELD_OUT = 24               # validation rows of every old voice
EMOTION_START = 105000                  # the step of runs/acoustic-focus/last.pt

# GPU benchmark (--stage focus_bench). Dollars per hour; the cards as shown by Modal on 2026-12-27,
# processor and memory from third-party price lists. Measured peak: 20.4 GiB, hence 32 for train_acoustic.
GPU_PRICES = {"A10": 0.99, "L40S": 1.99, "H100": 4.29}
CPU_CORE_PRICE, MEMORY_GIB_PRICE = 0.0473, 0.008
BENCH_CPU, BENCH_MEMORY = 8, 65536
BENCH_START = 85000         # the step of runs/acoustic/last.pt
BENCH_SETTLE = 100          # first steps that are not counted

VOCODER_KIND = "384x8"
VOCODER_INIT_PRETRAINED = False


def _env_gpu(var_name: str, default: str) -> str | None:
    val = os.environ.get(var_name, default).strip()
    return None if val.lower() in ("", "none", "cpu") else val


ANNOTATE_GPU = _env_gpu("MODAL_ANNOTATE_GPU", "A10G")
TRAIN_GPU = _env_gpu("MODAL_TRAIN_GPU", "H100")

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
src_vol = modal.Volume.from_name(SRC_VOLUME_NAME, create_if_missing=False)

_SMOKE_TEST_CMD = (
    "python -c \""
    "import be_phonemizer; "
    "from liltts.text import phonemize, SYMBOLS; "
    "assert len(SYMBOLS) == 106, len(SYMBOLS); "
    "ph = phonemize('Прывітанне, свет!'); "
    "assert not ph.unknown, ph.unknown; "
    "print('small-be-tts-good Rust BelG2P smoke OK:', ph.symbols)"
    "\""
)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libsndfile1", "ffmpeg", "curl", "ca-certificates", "tar", "build-essential")
    .pip_install(
        "torch==2.5.1",
        "torchaudio==2.5.1",
        "numpy>=1.24,<3",
        "soundfile>=0.12,<1",
        "librosa==0.11.0",
        "scipy>=1.10,<2",
        "pyarrow>=15",
        "huggingface-hub>=0.34,<1.0",
        "transformers==4.49.0",
        "onnx",
        "onnxruntime",
        "einops",
        "pyyaml",
        "encodec",
    )
    .run_commands(
        "pip install --no-deps vocos",
        "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal",
    )
    .env({
        "PATH": "/root/.cargo/bin:/usr/local/bin:/usr/bin:/bin",
        "PYTHONPATH": "/opt/liltts-be/src:/opt/liltts-be/scripts",
    })
    .add_local_dir(
        REPO_ROOT,
        "/opt/liltts-be",
        copy=True,
        ignore=[".git", "__pycache__", "*.pyc", ".pytest_cache", "runs", "onnx", "samples", "belg2p_cache.jsonl", "wheels", "data", "rust/target", "target", "train_modal.py"],
    )
    .run_commands(
        "pip install /opt/liltts-be/rust",
        "pip install --no-deps -e /opt/liltts-be",
        _SMOKE_TEST_CMD,
    )
)


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _copy_if_exists(src: Path, dst: Path, label: str | None = None) -> None:
    from concurrent.futures import ThreadPoolExecutor

    if not src.exists():
        return
    if not src.is_dir():
        if not src.name.endswith(".tmp"):
            _atomic_copy_file(src, dst)
        return
    files = [p for p in src.rglob("*") if p.is_file() and not p.name.endswith(".tmp")]
    if not files:
        dst.mkdir(parents=True, exist_ok=True)
        return
    for d in {dst / p.relative_to(src).parent for p in files}:
        d.mkdir(parents=True, exist_ok=True)
    tag = label or src.name
    total = len(files)
    if total >= 100:
        print(f"Syncing {tag}: {total} files...", flush=True)

    def _copy_one(p: Path) -> None:
        _atomic_copy_file(p, dst / p.relative_to(src))

    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(_copy_one, files))


def _save_features_tar(local_features: Path, vol_tar: Path) -> None:
    """Pack features directory (potentially 223k+ .pt files) into one uncompressed tar on Volume."""
    vol_tar.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = vol_tar.with_suffix(".tar.tmp")
    print(f"Packing {local_features} -> {tmp_tar} ...", flush=True)
    subprocess.run(
        ["tar", "-cf", str(tmp_tar), "-C", str(local_features.parent), local_features.name],
        check=True,
    )
    os.replace(tmp_tar, vol_tar)
    print(f"Saved {vol_tar} ({vol_tar.stat().st_size / 1e9:.2f} GB)", flush=True)


def _restore_features_tar(vol_tar: Path, local_work: Path) -> Path:
    """Extract features.tar from Volume onto fast local disk."""
    target = local_work / "features"
    if target.exists() and (target / ".complete").exists():
        return target
    if not vol_tar.exists():
        raise FileNotFoundError(f"Missing {vol_tar}; run --stage prepare first.")
    local_work.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {vol_tar} ({vol_tar.stat().st_size / 1e9:.2f} GB) -> {local_work} ...", flush=True)
    subprocess.run(["tar", "-xf", str(vol_tar), "-C", str(local_work)], check=True)
    return target


class _BackgroundAtomicSync:
    def __init__(self, local_dir: Path, vol_dir: Path, interval: float = 300.0) -> None:
        self.local_dir = local_dir
        self.vol_dir = vol_dir
        self.interval = interval
        self._stop = threading.Event()
        self._mtimes: dict[str, float] = {}
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def sync_once(self) -> None:
        if not self.local_dir.exists():
            return
        changed = False
        for p in sorted(self.local_dir.rglob("*")):
            if not p.is_file() or p.name.endswith(".tmp"):
                continue
            rel = str(p.relative_to(self.local_dir))
            try:
                mtime = p.stat().st_mtime
                if self._mtimes.get(rel) == mtime:
                    continue
                size1 = p.stat().st_size
                time.sleep(0.5)
                if p.stat().st_size != size1:
                    continue
                _atomic_copy_file(p, self.vol_dir / rel)
                self._mtimes[rel] = p.stat().st_mtime
                changed = True
            except FileNotFoundError:
                continue
        if changed:
            vol.commit()

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                self.sync_once()
            except Exception as exc:
                print(f"Background sync warning: {exc}", flush=True)

    def __enter__(self) -> "_BackgroundAtomicSync":
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._stop.set()
        self._thread.join(timeout=15)
        self.sync_once()


def _base_env(cache_path: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["TINY_VOCA_BELG2P_CACHE"] = str(cache_path)
    env["PYTHONPATH"] = "/opt/liltts-be/src:/opt/liltts-be/scripts"
    return env


def _load_config() -> dict:
    return json.loads(Path(REMOTE_CONFIG_PATH.as_posix()).read_text(encoding="utf-8"))


def _write_local_config(dst: Path) -> dict:
    cfg_data = _load_config()
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cfg_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, dst)
    return cfg_data


def _focus_labels_path(acoustic_run: str) -> Path:
    """The labels an acoustic run was trained with. They lie outside the run: its folder must start empty."""
    return VOL_WORK / "focus_labels" / f"{acoustic_run}.json"


def _keep_focus_labels(acoustic_run: str, labels: bytes) -> None:
    """Store the labels of a new run; a run that has labels already must go on with the same ones."""
    if not isinstance(json.loads(labels), dict):
        raise ValueError("the focus labels must be a JSON object keyed by row id")
    path = _focus_labels_path(acoustic_run)
    if path.exists() and path.read_bytes() != labels:
        if (VOL_WORK / "runs" / acoustic_run / "last.pt").exists():
            raise ValueError(f"run {acoustic_run!r} was started with other focus labels; choose another run name")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_bytes(labels)
    os.replace(tmp, path)


def _place_focus_labels(acoustic_run: str) -> Path | None:
    """Put the labels where the generator scripts look for them, or make sure that none lie there."""
    target, source = LOCAL_WORK / "focus.json", _focus_labels_path(acoustic_run)
    if source.exists():
        _atomic_copy_file(source, target)
        print(f"Focus labels of {acoustic_run} -> {target}", flush=True)
        return target
    target.unlink(missing_ok=True)
    return None


def _rewrite_annotation_roots(ann_dir: Path, feat_dir: Path) -> None:
    status_path = ann_dir / "annotations.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    status["acoustic_root"] = str(feat_dir.resolve())
    tmp = status_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, status_path)


def _filter_oversized_tokens(ann_dir: Path, symbol_limit: int) -> None:
    """Drop any annotation rows exceeding symbol_limit so SpeechDataset never rejects them."""
    status_path = ann_dir / "annotations.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    counts = {}
    for split in ("train", "validation", "test"):
        mp = ann_dir / f"{split}.jsonl"
        kept, dropped = [], 0
        for line in mp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if len(row["tokens"]) <= symbol_limit:
                kept.append(line)
            else:
                dropped += 1
        if dropped:
            mp.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
            print(f"Filtered {dropped} oversized rows (> {symbol_limit} tokens) from {split}.jsonl", flush=True)
        counts[split] = len(kept)
    status["counts"] = counts
    status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _pack_vocoder_from_features(ann_dir: Path, feat_dir: Path, out_dir: Path, voices: list[str]) -> None:
    """Pack accepted Belarusian clips from features/*.pt into vocoder_data/{audio.int16,index.npz,index.json}."""
    import numpy as np
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    offset = 0
    tmp_bin = out_dir / "audio.int16.tmp"
    with tmp_bin.open("wb") as sink:
        for split in ("train", "validation", "test"):
            manifest = ann_dir / f"{split}.jsonl"
            held = split != "train"
            for line in manifest.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                pt = torch.load(feat_dir / rec["path"], map_location="cpu", weights_only=True)
                wave = pt["wave"].float().numpy()
                peak = float(np.abs(wave).max()) if wave.size else 0.0
                if wave.size == 0 or not np.isfinite(wave).all():
                    continue
                pcm = np.clip(np.rint(wave * 32767.0), -32768, 32767).astype(np.int16)
                sink.write(pcm.tobytes())
                rows.append((offset, len(pcm), voices.index(rec["speaker"]), peak, held))
                offset += len(pcm)

    os.replace(tmp_bin, out_dir / "audio.int16")
    cols = list(zip(*rows))
    np.savez(
        out_dir / "index.npz",
        offset=np.array(cols[0], dtype=np.int64),
        length=np.array(cols[1], dtype=np.int64),
        voice=np.array(cols[2], dtype=np.int16),
        peak=np.array(cols[3], dtype=np.float32),
        held=np.array(cols[4], dtype=bool),
    )
    (out_dir / "index.json").write_text(
        json.dumps({"voices": voices, "rate": 24000, "samples": offset, "skipped": []}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    print(f"Packed vocoder corpus: {len(rows)} clips ({offset / 24000 / 3600:.2f} h) -> {out_dir}", flush=True)


def _parse_parts(kirori_parts: str) -> list[int]:
    if not kirori_parts.strip():
        return list(KIRORI_ALL_PARTS)
    parts = [int(x.strip()) for x in kirori_parts.split(",") if x.strip()]
    for p in parts:
        if p not in KIRORI_ALL_PARTS:
            raise ValueError(f"Invalid kirori part {p}; must be 1..10")
    return sorted(set(parts))


@app.function(
    image=image,
    cpu=16,
    memory=65536,
    volumes={
        VOL_MOUNT.as_posix(): vol,
        SRC_VOL_MOUNT.as_posix(): src_vol,
    },
    timeout=21600,
    secrets=[modal.Secret.from_name("gemini-api-key")] if NORMALIZE_WITH_GEMINI else [],
)
def prepare(force: bool = False, kirori_parts: str = "", max_male_hours: float = 20.0) -> None:
    """Download kirori250k part-by-part up to max_male_hours (MALE1) + FEMALE1 -> liltts prepare -> features.tar."""
    import csv
    import hashlib
    import math
    import random
    import re
    from collections import defaultdict

    import numpy as np
    import soundfile as sf
    import torch
    from huggingface_hub import snapshot_download
    from scipy.signal import resample_poly

    from liltts.belg2p_backend import needs_normalization

    if (not force) and FEATURES_TAR.exists() and (VOL_WORK / "config_be.json").exists():
        print("features.tar already exists on volume; skipping (pass --force-prepare to rebuild).", flush=True)
        return

    token = os.environ.get("HF_TOKEN") or None

    VOL_WORK.mkdir(parents=True, exist_ok=True)
    LOCAL_WORK.mkdir(parents=True, exist_ok=True)

    cfg_path = LOCAL_WORK / "config_be.json"
    cfg_data = _write_local_config(cfg_path)
    sr_target = int(cfg_data.get("sampling_rate_hz", 24000))

    raw_dir = LOCAL_WORK / "raw_dataset"
    wav_dir = raw_dir / "wav24k"
    wav_dir.mkdir(parents=True, exist_ok=True)

    seen_text_hashes: set[str] = set()
    splits: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    stats: dict[str, int] = defaultdict(int)
    not_readable: list[dict] = []
    normalizer = None
    if NORMALIZE_WITH_GEMINI:
        from liltts.normalize_llm import GeminiNormalizer
        normalizer = GeminiNormalizer(VOL_WORK / "gemini_normalized.jsonl")

    def _readable(voice_id: str, txt: str) -> str | None:
        """The text in words, or None when it has to be skipped."""
        problem = needs_normalization(txt)
        if problem is None:
            return txt
        reason, piece = problem
        spoken = normalizer(txt) if normalizer else None
        not_readable.append({"voice_id": voice_id, "reason": reason, "piece": piece, "text": txt, "normalized": spoken})
        if spoken is None:
            stats[f"needs_normalization:{voice_id}:{reason}"] += 1
        return spoken

    kirori_dir = LOCAL_WORK / "kirori250k_raw"
    raw_tar = VOL_WORK / "raw_dataset_cache.tar"
    if (not force) and raw_tar.exists():
        print(f">>> Restoring cached raw audio from {raw_tar}...", flush=True)
        subprocess.run(["tar", "-xf", str(raw_tar), "-C", str(LOCAL_WORK)], check=True)
    else:
        # 1. Import FEMALE1 clips read-only from tiny-voca-be-advanced (preserving original splits).
        print(">>> Importing FEMALE1 from tiny-voca-be-advanced...", flush=True)
        female_count = 0
        female_sec = 0.0
        for sp in ("train", "validation", "test"):
            ann_path = SRC_VOL_WORK / "annotations" / f"{sp}.jsonl"
            if not ann_path.exists():
                continue
            for line in ann_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("speaker") != "FEMALE1":
                    continue
                txt = re.sub(r"\s+", " ", (rec.get("text") or "")).strip()
                if not txt or len(txt) > 350:
                    stats["female_bad_text"] += 1
                    continue
                th = hashlib.sha256(txt.encode("utf-8")).hexdigest()
                if th in seen_text_hashes:
                    stats["female_dup"] += 1
                    continue
                txt = _readable("FEMALE1", txt)
                if txt is None:
                    continue
                pt_path = SRC_VOL_WORK / "features" / rec["path"]
                if not pt_path.exists():
                    stats["female_missing_pt"] += 1
                    continue
                pt = torch.load(pt_path, map_location="cpu", weights_only=True)
                wav = pt["wave"].float().numpy()
                dur = len(wav) / float(sr_target)
                if dur < 0.5 or dur > 20.0 or not np.isfinite(wav).all():
                    stats["female_bad_audio"] += 1
                    continue
                peak = float(np.max(np.abs(wav)))
                if peak > 0.99:
                    wav = wav * (0.99 / peak)
                seen_text_hashes.add(th)
                female_count += 1
                female_sec += dur
                uid = f"female1_{female_count:06d}"
                sf.write(wav_dir / f"{uid}.wav", wav, sr_target, subtype="PCM_16")
                splits[sp].append({
                    "id": uid,
                    "audio": f"wav24k/{uid}.wav",
                    "text": txt,
                    "voice_id": "FEMALE1",
                    "split": sp,
                })
        print(f"    FEMALE1 imported: {female_count} clips ({female_sec / 3600:.2f} h)", flush=True)

        # 2. Download private archivartaunik/kirori250k (MALE1) part-by-part until max_male_hours is reached.
        from huggingface_hub import hf_hub_download

        parts = _parse_parts(kirori_parts)
        kirori_dir = LOCAL_WORK / "kirori250k_raw"
        kirori_dir.mkdir(parents=True, exist_ok=True)
        meta_csv = Path(
            hf_hub_download(
                repo_id=KIRORI_REPO,
                filename="metadata.csv",
                repo_type="dataset",
                local_dir=str(kirori_dir),
                token=token,
            )
        )
        rows_by_part: dict[int, list[dict]] = defaultdict(list)
        with meta_csv.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                rel_audio = row["file_name"].strip()
                for p in parts:
                    if rel_audio.startswith(f"audio_part_{p:04d}/"):
                        rows_by_part[p].append(row)
                        break

        max_male_sec = max_male_hours * 3600.0 if max_male_hours > 0 else float("inf")
        rng = random.Random(20261226)
        male_items: list[dict] = []
        male_sec = 0.0

        for p in parts:
            if male_sec >= max_male_sec:
                print(f"    Reached {male_sec / 3600:.2f} h >= {max_male_hours:.1f} h cap; stopping before part {p:04d}.", flush=True)
                break
            part_rows = rows_by_part.get(p, [])
            if not part_rows:
                continue
            print(f">>> Fetching {KIRORI_REPO} audio_part_{p:04d} directly from metadata.csv ({len(part_rows)} rows, no list_repo_tree)...", flush=True)
            from concurrent.futures import ThreadPoolExecutor
            import requests

            rng.shuffle(part_rows)
            # Filter text readability and duplicates BEFORE making HTTP requests!
            candidate_rows = []
            for row in part_rows:
                txt = re.sub(r"\s+", " ", (row["text"] or "")).strip()
                if not txt or len(txt) > 350:
                    stats["male_bad_text"] += 1
                    continue
                th = hashlib.sha256(txt.encode("utf-8")).hexdigest()
                if th in seen_text_hashes:
                    stats["male_dup"] += 1
                    continue
                txt_clean = _readable("MALE1", txt)
                if txt_clean is None:
                    continue
                seen_text_hashes.add(th)
                candidate_rows.append((row["file_name"].strip(), txt_clean, th))

            print(f"    part {p:04d}: {len(candidate_rows)} readable unique candidates after text filter", flush=True)

            _tls = threading.local()

            def _get_session() -> requests.Session:
                sess = getattr(_tls, "session", None)
                if sess is None:
                    sess = requests.Session()
                    if token:
                        sess.headers["Authorization"] = f"Bearer {token}"
                    _tls.session = sess
                return sess

            def _download_one(item: tuple[str, str, str]) -> tuple[str, str, str, Path | None]:
                rel_audio, txt_clean, th = item
                dst = kirori_dir / rel_audio
                if dst.exists() and dst.stat().st_size > 44:
                    return rel_audio, txt_clean, th, dst
                dst.parent.mkdir(parents=True, exist_ok=True)
                url = f"https://huggingface.co/datasets/{KIRORI_REPO}/resolve/main/{rel_audio}"
                sess = _get_session()
                for attempt in range(8):
                    try:
                        resp = sess.get(url, timeout=30)
                        if resp.status_code in (429, 502, 503, 504):
                            wait = float(resp.headers.get("Retry-After", min(30.0, 1.5 * (2 ** attempt))))
                            time.sleep(min(wait, 60.0))
                            continue
                        resp.raise_for_status()
                        tmp = dst.with_suffix(".wav.tmp")
                        tmp.write_bytes(resp.content)
                        os.replace(tmp, dst)
                        return rel_audio, txt_clean, th, dst
                    except Exception:
                        if attempt >= 4:
                            return rel_audio, txt_clean, th, None
                        time.sleep(min(15.0, 1.0 * (attempt + 1)))
                return rel_audio, txt_clean, th, None

            batch_size = 2000
            for b_start in range(0, len(candidate_rows), batch_size):
                if male_sec >= max_male_sec:
                    break
                chunk = candidate_rows[b_start : b_start + batch_size]
                with ThreadPoolExecutor(max_workers=12) as pool:
                    downloaded = list(pool.map(_download_one, chunk))
                for rel_audio, txt_clean, th, wav_src in downloaded:
                    if male_sec >= max_male_sec:
                        break
                    if wav_src is None or not wav_src.exists():
                        stats["male_missing_wav"] += 1
                        continue
                    try:
                        info = sf.info(wav_src)
                        if info.duration < 0.5 or info.duration > 20.0:
                            stats["male_bad_dur"] += 1
                            continue
                        if info.samplerate != sr_target or info.channels != 1 or info.subtype != "PCM_16":
                            wav, sr = sf.read(wav_src, dtype="float32", always_2d=False)
                            if wav.ndim > 1:
                                wav = wav.mean(axis=1)
                            if sr != sr_target:
                                g = math.gcd(sr, sr_target)
                                wav = resample_poly(wav, sr_target // g, sr // g).astype(np.float32)
                            peak = float(np.max(np.abs(wav)))
                            if peak > 0.99:
                                wav = wav * (0.99 / peak)
                            if not np.isfinite(wav).all() or float(np.sqrt(np.mean(wav ** 2))) < 1e-5:
                                stats["male_bad_audio"] += 1
                                continue
                            uid_num = len(male_items) + 1
                            uid = f"male1_{uid_num:06d}"
                            sf.write(wav_dir / f"{uid}.wav", wav, sr_target, subtype="PCM_16")
                            audio_rel = f"wav24k/{uid}.wav"
                        else:
                            uid_num = len(male_items) + 1
                            uid = f"male1_{uid_num:06d}"
                            audio_rel = os.path.relpath(wav_src, raw_dir)
                        male_sec += info.duration
                        male_items.append({
                            "id": uid,
                            "audio": audio_rel,
                            "text": txt_clean,
                            "voice_id": "MALE1",
                        })
                    except Exception:
                        stats["male_error"] += 1
                        continue
                print(
                    f"    part {p:04d} [{min(b_start + batch_size, len(candidate_rows))}/{len(candidate_rows)}]: "
                    f"MALE1={len(male_items)} clips ({male_sec / 3600:.2f} h), missing={stats['male_missing_wav']}",
                    flush=True,
                )
            print(f"    After part {p:04d}: MALE1 accepted {len(male_items)} clips ({male_sec / 3600:.2f} h)", flush=True)
        print(f"    MALE1 (kirori250k) final accepted: {len(male_items)} clips ({male_sec / 3600:.2f} h)", flush=True)

        rng.shuffle(male_items)
        n_val = min(60, max(16, int(round(len(male_items) * 0.005))))
        n_test = min(60, max(16, int(round(len(male_items) * 0.005))))
        for sp, items in (
            ("validation", male_items[:n_val]),
            ("test", male_items[n_val : n_val + n_test]),
            ("train", male_items[n_val + n_test :]),
        ):
            for item in items:
                splits[sp].append({**item, "split": sp})

        for sp, items in splits.items():
            rng.shuffle(items)
            mp = raw_dir / f"{sp}.jsonl"
            with mp.open("w", encoding="utf-8") as f:
                for item in items:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")

        with (VOL_WORK / "needs_normalization.jsonl").open("w", encoding="utf-8") as f:
            for item in not_readable:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print("Skipped stats:", dict(stats), flush=True)
        print(
            f"Splits: train={len(splits['train'])}, val={len(splits['validation'])}, test={len(splits['test'])}",
            flush=True,
        )

        # Checkpoint raw audio (both FEMALE1 and kirori250k MALE1) before running liltts prepare.
        kirori_tmp_tar = raw_tar.with_suffix(".tar.tmp")
        print(f">>> Caching raw_dataset + kirori250k_raw -> {raw_tar}...", flush=True)
        subprocess.run(
            ["tar", "-cf", str(kirori_tmp_tar), "-C", str(LOCAL_WORK), "raw_dataset", "kirori250k_raw"],
            check=True,
        )
        os.replace(kirori_tmp_tar, raw_tar)
        vol.commit()
        print(f"    Cached {raw_tar} ({raw_tar.stat().st_size / 1e9:.2f} GB)", flush=True)

    # 3. Extract acoustic features via `liltts prepare` with resumable worker fallback.
    features_dir = LOCAL_WORK / "features"
    env = _base_env(LOCAL_WORK / "belg2p_cache.jsonl")
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMBA_NUM_THREADS"] = "1"
    env["NUMBA_THREADING_LAYER"] = "workqueue"
    env["NUMBA_CACHE_DIR"] = "/tmp/numba_cache"
    env["MALLOC_ARENA_MAX"] = "2"

    for sp in ("validation", "test", "train"):
        last_err = None
        for workers in (8, 4, 2, 1):
            print(f">>> liltts prepare: {sp} (workers={workers})", flush=True)
            res = subprocess.run(
                [
                    "python", "-m", "liltts", "prepare",
                    "--inputs", str(raw_dir / f"{sp}.jsonl"),
                    "--output", str(features_dir),
                    "--split", sp,
                    "--transcript-column", "text",
                    "--voice-column", "voice_id",
                    "--config", str(cfg_path),
                    "--workers", str(workers),
                    "--resume",
                ],
                env=env,
            )
            if res.returncode == 0:
                last_err = None
                break
            last_err = res.returncode
            print(f"    WARNING: liltts prepare {sp} (workers={workers}) exited {res.returncode}; retrying with fewer workers...", flush=True)
        if last_err is not None:
            raise RuntimeError(f"liltts prepare failed for {sp} even with workers=1 (exit {last_err})")

    # Free raw audio disk before tarring features.
    shutil.rmtree(kirori_dir, ignore_errors=True)
    shutil.rmtree(raw_dir, ignore_errors=True)

    (features_dir / ".complete").write_text("ok\n", encoding="utf-8")
    _atomic_copy_file(cfg_path, VOL_WORK / "config_be.json")
    _save_features_tar(features_dir, FEATURES_TAR)
    vol.commit()
    print("prepare completed and committed to small-be-tts-good volume.", flush=True)


def _merge_extra_features(features_dir: Path, extra_tar: Path, local_work: Path) -> bool:
    """Merge features_female_extra.tar into features_dir if present (disjoint text_hash across splits)."""
    if not extra_tar.exists():
        return False
    marker = features_dir / ".merged_female_extra"
    if marker.exists():
        return False

    print(f">>> Merging {extra_tar} ({extra_tar.stat().st_size / 1e9:.2f} GB) into {features_dir}...", flush=True)
    extra_parent = local_work / "_extra_merge"
    shutil.rmtree(extra_parent, ignore_errors=True)
    extra_parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "-xf", str(extra_tar), "-C", str(extra_parent)], check=True)
    extra_dir = extra_parent / "features_female_extra"

    seen_hashes: set[str] = set()
    for sp in ("train", "validation", "test"):
        mp = features_dir / f"{sp}.jsonl"
        if mp.exists():
            for line in mp.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    seen_hashes.add(json.loads(line)["text_hash"])

    added = 0
    skipped = 0
    for sp in ("train", "validation", "test"):
        src_mp = extra_dir / f"{sp}.jsonl"
        dst_mp = features_dir / f"{sp}.jsonl"
        if not src_mp.exists():
            continue
        dst_sp_dir = features_dir / sp
        dst_sp_dir.mkdir(parents=True, exist_ok=True)
        out_lines = []
        for line in src_mp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            th = row["text_hash"]
            if th in seen_hashes:
                skipped += 1
                continue
            src_pt = extra_dir / row["path"]
            dst_pt = features_dir / row["path"]
            dst_pt.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src_pt), str(dst_pt))
            seen_hashes.add(th)
            out_lines.append(line)
            added += 1
        if out_lines:
            with dst_mp.open("a", encoding="utf-8") as f:
                f.write("\n".join(out_lines) + "\n")

    shutil.rmtree(extra_parent, ignore_errors=True)
    marker.write_text("ok\n", encoding="utf-8")
    print(f"    Merged extra FEMALE1: +{added} clips (skipped {skipped} duplicate texts)", flush=True)
    return added > 0


@app.function(
    image=image,
    gpu=ANNOTATE_GPU,
    cpu=8 if ANNOTATE_GPU else 16,
    memory=65536,
    volumes={VOL_MOUNT.as_posix(): vol},
    timeout=43200,
)
def annotate(force: bool = False, source_revision: str = "kirori-female1-v1") -> None:
    """Run BelG2P + Mode B wav2vec2-lv-60 alignment via liltts annotate and pack vocoder_data."""
    import torch
    from huggingface_hub import snapshot_download

    if (
        (not force)
        and (VOL_WORK / "annotations" / "summary.json").exists()
        and (VOL_WORK / "vocoder_data" / "index.npz").exists()
    ):
        print("Annotations and vocoder_data already exist on volume; skipping (pass --force-annotate to rebuild).", flush=True)
        return

    LOCAL_WORK.mkdir(parents=True, exist_ok=True)
    for sub in ("config_be.json", "belg2p_cache.jsonl"):
        _copy_if_exists(VOL_WORK / sub, LOCAL_WORK / sub, sub)
    if not force:
        _copy_if_exists(VOL_WORK / "annotations", LOCAL_WORK / "annotations", "annotations")

    features_dir = _restore_features_tar(FEATURES_TAR, LOCAL_WORK)
    extra_tar = VOL_WORK / "features_female_extra.tar"
    if _merge_extra_features(features_dir, extra_tar, LOCAL_WORK):
        _save_features_tar(features_dir, FEATURES_TAR)
        vol.commit()
    cfg_path = LOCAL_WORK / "config_be.json"
    if not cfg_path.exists():
        _write_local_config(cfg_path)
    cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
    annotations_dir = LOCAL_WORK / "annotations"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    snapshot_download(
        "facebook/wav2vec2-lv-60-espeak-cv-ft",
        allow_patterns=["*.json", "*.safetensors", "*.bin", "*.txt"],
    )

    env = _base_env(LOCAL_WORK / "belg2p_cache.jsonl")
    with _BackgroundAtomicSync(annotations_dir, VOL_WORK / "annotations", interval=300.0):
        subprocess.run(
            [
                "python", "-m", "liltts", "annotate",
                "--features", str(features_dir),
                "--output", str(annotations_dir),
                "--source-revision", source_revision,
                "--config", str(cfg_path),
                "--device", device,
                "--resume",
            ],
            env=env,
            check=True,
        )

    _filter_oversized_tokens(annotations_dir, int(cfg_data.get("symbol_limit", 512)))
    _copy_if_exists(LOCAL_WORK / "belg2p_cache.jsonl", VOL_WORK / "belg2p_cache.jsonl", "belg2p_cache")
    _copy_if_exists(annotations_dir, VOL_WORK / "annotations", "annotations")

    summary_file = annotations_dir / "summary.json"
    if summary_file.exists():
        summary = json.loads(summary_file.read_text(encoding="utf-8"))
        print(json.dumps({k: v for k, v in summary.items() if k != "phone_duration_frames"}, indent=2, ensure_ascii=False), flush=True)

    _pack_vocoder_from_features(annotations_dir, features_dir, LOCAL_WORK / "vocoder_data", list(cfg_data["voice_names"]))
    _copy_if_exists(LOCAL_WORK / "vocoder_data", VOL_WORK / "vocoder_data", "vocoder_data")
    vol.commit()
    print("annotate completed and committed to small-be-tts-good volume.", flush=True)


def _acoustic_command(
    cfg_path: Path,
    ann_dir: Path,
    output: Path,
    steps: int,
    frames_per_batch: int = 20000,
    batch_rows_limit: int = 64,
    learning_rate: float = 4e-4,
    rate_half_life: int = 30000,
    female_oversample: int = 2,
    checkpoint_every: int = 5000,
    milestone_every: int = 20000,
    time_limit: int = 82800,
) -> list[str]:
    """The training command that the real run and the GPU benchmark share."""
    command = [
        "python", "-u", "-m", "liltts", "train",
        "--train", str(ann_dir / "train.jsonl"),
        "--validation", str(ann_dir / "validation.jsonl"),
        "--config", str(cfg_path),
        "--output", str(output),
        "--frames-per-batch", str(frames_per_batch),
        "--batch-rows-limit", str(batch_rows_limit),
        "--learning-rate", str(learning_rate),
        "--rate-half-life", str(rate_half_life),
        "--steps", str(steps),
        "--checkpoint-every", str(checkpoint_every),
        "--milestone-every", str(milestone_every),
        "--report-every", "50",
        "--time-limit", str(time_limit),
        "--max-parameters", "6000000",
        "--bf16",
        "--lazy-checks",
        "--seed", "42",
    ]
    if female_oversample > 1:
        command += ["--oversample", json.dumps({"female1_": female_oversample})]
    return command


@app.function(
    image=image,
    gpu=TRAIN_GPU,
    cpu=8,
    memory=32768,
    volumes={VOL_MOUNT.as_posix(): vol},
    timeout=86400,
)
def train_acoustic(
    steps: int = 60000,
    frames_per_batch: int = 20000,
    batch_rows_limit: int = 64,
    learning_rate: float = 4e-4,
    rate_half_life: int = 30000,
    female_oversample: int = 2,
    checkpoint_every: int = 5000,
    milestone_every: int = 20000,
    time_limit: int = 82800,
    run_name: str = "acoustic",
    start_from_run: str = "",
    focus_labels: bytes | None = None,
) -> None:
    """Train Looped Transformer v2 acoustic model (source-filter stage + critics).

    ``focus_labels`` (the bytes of focus.json) adds the focus stage; ``start_from_run`` continues the
    finished weights of another run in a new one.
    """
    LOCAL_WORK.mkdir(parents=True, exist_ok=True)
    if start_from_run == run_name:
        raise ValueError("a run cannot start from itself")
    if focus_labels is not None:
        _keep_focus_labels(run_name, focus_labels)
    for sub in ("config_be.json", "belg2p_cache.jsonl", "annotations"):
        _copy_if_exists(VOL_WORK / sub, LOCAL_WORK / sub, sub)
    feat_dir = _restore_features_tar(FEATURES_TAR, LOCAL_WORK)

    cfg_path = LOCAL_WORK / "config_be.json"
    ann_dir = LOCAL_WORK / "annotations"
    _rewrite_annotation_roots(ann_dir, feat_dir)
    focus_path = _place_focus_labels(run_name)
    if focus_path is not None:
        cfg_path = LOCAL_WORK / "config_be_focus.json"
        shutil.copy2(FOCUS_CONFIG_PATH.as_posix(), cfg_path)

    local_run = LOCAL_WORK / "runs" / run_name
    vol_run = VOL_WORK / "runs" / run_name
    if (vol_run / "last.pt").exists():      # without a checkpoint there is nothing to go on with
        _copy_if_exists(vol_run, local_run, run_name)
    local_run.mkdir(parents=True, exist_ok=True)
    vol_run.mkdir(parents=True, exist_ok=True)

    cmd = _acoustic_command(
        cfg_path, ann_dir, local_run, steps, frames_per_batch, batch_rows_limit, learning_rate, rate_half_life,
        female_oversample, checkpoint_every, milestone_every, time_limit,
    ) + ["--lazy-read"]
    last_ckpt = local_run / "last.pt"
    if last_ckpt.exists():
        cmd += ["--resume", str(last_ckpt)]
        print(f"Resuming acoustic training from {last_ckpt}", flush=True)
    elif start_from_run:
        origin = LOCAL_WORK / "start_from.pt"
        _atomic_copy_file(VOL_WORK / "runs" / start_from_run / "last.pt", origin)
        cmd += ["--start-from", str(origin)]
        print(f"New run {run_name} from the weights of {start_from_run}", flush=True)
    if focus_path is not None:
        cmd += ["--focus", str(focus_path)]

    env = _base_env(LOCAL_WORK / "belg2p_cache.jsonl")
    with _BackgroundAtomicSync(local_run, vol_run, interval=300.0):
        subprocess.run(cmd, env=env, check=True)
    print(f"train_acoustic finished -> {vol_run}", flush=True)


@app.function(
    image=image,
    gpu=TRAIN_GPU,
    cpu=8,
    memory=65536,
    volumes={VOL_MOUNT.as_posix(): vol},
    timeout=86400,
)
def train_vocoder(
    kind: str = VOCODER_KIND,
    init_pretrained: bool = VOCODER_INIT_PRETRAINED,
    steps: int = 250000,
    batch: int = 16,
    lr: float = 5e-4,
    mrd: float = 0.1,
    checkpoint_every: int = 2000,
    milestone_every: int = 50000,
    run_name: str = "vocoder-384x8",
) -> None:
    """Train compact Vocos 384x8 wave stage from scratch on packed Belarusian recordings."""
    if init_pretrained:
        from huggingface_hub import snapshot_download
        snapshot_download("charactr/vocos-mel-24khz")

    LOCAL_WORK.mkdir(parents=True, exist_ok=True)
    _copy_if_exists(VOL_WORK / "vocoder_data", LOCAL_WORK / "vocoder_data", "vocoder_data")

    local_run = LOCAL_WORK / "runs" / run_name
    vol_run = VOL_WORK / "runs" / run_name
    _copy_if_exists(vol_run, local_run, run_name)
    local_run.mkdir(parents=True, exist_ok=True)

    cmd = [
        "python", "-u", "/opt/liltts-be/scripts/vocoder_train.py",
        str(LOCAL_WORK / "vocoder_data"),
        str(local_run),
        "--kind", kind,
        "--steps", str(steps),
        "--batch", str(batch),
        "--lr", str(lr),
        "--mrd", str(mrd),
        "--checkpoint-every", str(checkpoint_every),
        "--milestone-every", str(milestone_every),
        "--evaluate-every", "10000",
    ]
    if init_pretrained:
        cmd.append("--init-pretrained")

    env = _base_env(LOCAL_WORK / "belg2p_cache.jsonl")
    with _BackgroundAtomicSync(local_run, vol_run, interval=300.0):
        subprocess.run(cmd, env=env, check=True)
    print(f"train_vocoder finished -> {vol_run}", flush=True)


@app.function(
    image=image,
    gpu=TRAIN_GPU,
    cpu=8,
    memory=65536,
    volumes={VOL_MOUNT.as_posix(): vol},
    timeout=21600,
)
def train_head(
    steps: int = 15000,
    acoustic_run: str = "acoustic",
    vocoder_run: str = "vocoder-384x8",
    run_name: str = "head",
    head_prosody: str = "own",
    init_run: str = "",
) -> None:
    """Train coarse L1 MelStage (256x4) on frozen acoustic states."""
    LOCAL_WORK.mkdir(parents=True, exist_ok=True)
    for sub in ("belg2p_cache.jsonl", "annotations"):
        _copy_if_exists(VOL_WORK / sub, LOCAL_WORK / sub, sub)
    feat_dir = _restore_features_tar(FEATURES_TAR, LOCAL_WORK)
    _rewrite_annotation_roots(LOCAL_WORK / "annotations", feat_dir)
    _place_focus_labels(acoustic_run)

    ckpt = LOCAL_WORK / "runs" / acoustic_run / "inference.pt"
    _copy_if_exists(VOL_WORK / "runs" / acoustic_run / "inference.pt", ckpt)
    voc_src = sorted((VOL_WORK / "runs" / vocoder_run).glob("vocoder-*.pt"))
    if not voc_src:
        raise FileNotFoundError(f"No vocoder-*.pt milestone found in {VOL_WORK / 'runs' / vocoder_run}")
    voc_local = LOCAL_WORK / "vocoder_init.pt"
    _atomic_copy_file(voc_src[-1], voc_local)

    local_run = LOCAL_WORK / "runs" / run_name
    vol_run = VOL_WORK / "runs" / run_name
    local_run.mkdir(parents=True, exist_ok=True)

    cmd = [
        "python", "-u", "/opt/liltts-be/scripts/train_mel_head.py",
        str(ckpt), str(LOCAL_WORK), str(local_run),
        "--head", "256x4",
        "--vocoder", str(voc_local),
        "--head-prosody", head_prosody,
        "--batch-frames", "18000",
        "--max-batch", "64",
        "--eval-limit", "128",
        "--bf16",
        "--no-warmup",
        "--steps", str(steps),
        "--workers", "8",
        "--seed", "42",
    ]
    if init_run:
        start = VOL_WORK / "runs" / init_run / "head.pt"
        if not start.exists():
            raise FileNotFoundError(f"no head to start from: {start}")
        init_path = LOCAL_WORK / "init_head.pt"
        _atomic_copy_file(start, init_path)
        cmd += ["--init", str(init_path)]
    env = _base_env(LOCAL_WORK / "belg2p_cache.jsonl")
    with _BackgroundAtomicSync(local_run, vol_run, interval=300.0):
        subprocess.run(cmd, env=env, check=True)
    print(f"train_head finished -> {vol_run}", flush=True)


@app.function(
    image=image,
    gpu=TRAIN_GPU,
    cpu=8,
    memory=65536,
    volumes={VOL_MOUNT.as_posix(): vol},
    timeout=43200,
)
def train_flow(
    steps: int = 40000,
    acoustic_run: str = "acoustic",
    head_run: str = "head",
    run_name: str = "flow",
    head_prosody: str = "own",
    init_run: str = "",
) -> None:
    """Train compact ~2.58M SmallFlowDecoder on frozen acoustic model + L1 mu hint."""
    LOCAL_WORK.mkdir(parents=True, exist_ok=True)
    for sub in ("belg2p_cache.jsonl", "annotations"):
        _copy_if_exists(VOL_WORK / sub, LOCAL_WORK / sub, sub)
    feat_dir = _restore_features_tar(FEATURES_TAR, LOCAL_WORK)
    _rewrite_annotation_roots(LOCAL_WORK / "annotations", feat_dir)
    _place_focus_labels(acoustic_run)

    ckpt = LOCAL_WORK / "runs" / acoustic_run / "inference.pt"
    _copy_if_exists(VOL_WORK / "runs" / acoustic_run / "inference.pt", ckpt)
    mu_path = LOCAL_WORK / "runs" / head_run / "head.pt"
    _copy_if_exists(VOL_WORK / "runs" / head_run / "head.pt", mu_path)

    local_run = LOCAL_WORK / "runs" / run_name
    vol_run = VOL_WORK / "runs" / run_name
    local_run.mkdir(parents=True, exist_ok=True)

    cmd = [
        "python", "-u", "/opt/liltts-be/scripts/train_flow_head.py",
        str(ckpt), str(LOCAL_WORK), str(local_run),
        "--mu", str(mu_path),
        "--small",
        "--head-prosody", head_prosody,
        "--batch-frames", "18000",
        "--max-batch", "64",
        "--eval-limit", "128",
        "--bf16",
        "--no-warmup",
        "--steps", str(steps),
        "--workers", "8",
        "--seed", "42",
    ]
    if init_run:
        start = VOL_WORK / "runs" / init_run / "flow.pt"
        if not start.exists():
            raise FileNotFoundError(f"no flow to start from: {start}")
        init_path = LOCAL_WORK / "init_flow.pt"
        _atomic_copy_file(start, init_path)
        cmd += ["--init", str(init_path)]
    env = _base_env(LOCAL_WORK / "belg2p_cache.jsonl")
    with _BackgroundAtomicSync(local_run, vol_run, interval=300.0):
        subprocess.run(cmd, env=env, check=True)
    print(f"train_flow finished -> {vol_run}", flush=True)


@app.function(
    image=image,
    gpu=TRAIN_GPU,
    cpu=8,
    memory=65536,
    volumes={VOL_MOUNT.as_posix(): vol},
    timeout=43200,
)
def finetune_gen(
    steps: int = 15000,
    vocoder_kind: str = VOCODER_KIND,
    acoustic_run: str = "acoustic",
    flow_run: str = "flow",
    vocoder_run: str = "vocoder-384x8",
    run_name: str = "vocoder_gan",
    head_prosody: str = "own",
) -> None:
    """Fine-tune Vocos 384x8 GAN on frozen SmallFlowDecoder log-mel predictions (--mrd 0.5)."""
    LOCAL_WORK.mkdir(parents=True, exist_ok=True)
    for sub in ("config_be.json", "belg2p_cache.jsonl", "annotations"):
        _copy_if_exists(VOL_WORK / sub, LOCAL_WORK / sub, sub)
    feat_dir = _restore_features_tar(FEATURES_TAR, LOCAL_WORK)
    _rewrite_annotation_roots(LOCAL_WORK / "annotations", feat_dir)
    _place_focus_labels(acoustic_run)

    ckpt = LOCAL_WORK / "runs" / acoustic_run / "inference.pt"
    _copy_if_exists(VOL_WORK / "runs" / acoustic_run / "inference.pt", ckpt)
    flow_path = LOCAL_WORK / "runs" / flow_run / "flow.pt"
    _copy_if_exists(VOL_WORK / "runs" / flow_run / "flow.pt", flow_path)

    voc_dir = VOL_WORK / "runs" / vocoder_run
    voc_src = sorted(voc_dir.glob("vocoder-*.pt"))
    if not voc_src:
        raise FileNotFoundError(f"No vocoder-*.pt milestone in {voc_dir}")
    voc_local = LOCAL_WORK / "vocoder_init.pt"
    _atomic_copy_file(voc_src[-1], voc_local)
    critics_local = LOCAL_WORK / "vocoder_critics.pt"
    _atomic_copy_file(voc_dir / "last.pt", critics_local)

    first_voice = json.loads((LOCAL_WORK / "config_be.json").read_text(encoding="utf-8"))["voice_names"][0]

    local_run = LOCAL_WORK / "runs" / run_name
    vol_run = VOL_WORK / "runs" / run_name
    local_run.mkdir(parents=True, exist_ok=True)

    cmd = [
        "python", "-u", "/opt/liltts-be/scripts/finetune_generator.py",
        str(ckpt), str(LOCAL_WORK), str(local_run),
        "--flow", str(flow_path),
        "--flow-steps", "10",
        "--vocoder", vocoder_kind,
        "--vocoder-init", str(voc_local),
        "--critics", str(critics_local),
        "--head-prosody", head_prosody,
        "--batch-frames", "12000",
        "--max-batch", "32",
        "--eval-limit", "128",
        "--mrd", "0.5",
        "--ssim", "0",
        "--gvar", "0",
        "--lr", "1e-4",
        "--steps", str(steps),
        "--checkpoint-every", "5000",
        "--bf16",
        "--no-warmup",
        "--voice", first_voice,
        "--tags", "",
        "--seed", "42",
    ]
    env = _base_env(LOCAL_WORK / "belg2p_cache.jsonl")
    with _BackgroundAtomicSync(local_run, vol_run, interval=300.0):
        subprocess.run(cmd, env=env, check=True)
    print(f"finetune_gen finished -> {vol_run}", flush=True)


@app.function(
    image=image,
    cpu=4,
    memory=8192,
    volumes={VOL_MOUNT.as_posix(): vol},
    timeout=3600,
)
def export(
    acoustic_run: str = "acoustic",
    flow_run: str = "flow",
    gan_run: str = "vocoder_gan",
    neural: bool = True,
    output: str = "",
) -> None:
    """Attach SmallFlow + Vocos 384x8 GAN, synthesize Belarusian samples, and export ONNX."""
    LOCAL_WORK.mkdir(parents=True, exist_ok=True)
    _copy_if_exists(VOL_WORK / "belg2p_cache.jsonl", LOCAL_WORK / "belg2p_cache.jsonl")
    env = _base_env(LOCAL_WORK / "belg2p_cache.jsonl")

    ac_ckpt = VOL_WORK / "runs" / acoustic_run / "inference.pt"
    out_dir = VOL_WORK / output if output else VOL_WORK
    out_dir.mkdir(parents=True, exist_ok=True)
    final_ckpt = out_dir / "inference.pt"
    if neural:
        flow_pt = VOL_WORK / "runs" / flow_run / "flow.pt"
        voc_pt = VOL_WORK / "runs" / gan_run / "vocoder.pt"
        subprocess.run(
            [
                "python", "-u", "/opt/liltts-be/scripts/attach_generator.py",
                "--model", str(ac_ckpt),
                "--flow", str(flow_pt),
                "--vocoder", str(voc_pt),
                "--output", str(final_ckpt),
            ],
            env=env,
            check=True,
        )
    else:
        _atomic_copy_file(ac_ckpt, final_ckpt)

    samples_dir = out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    test_text = "Добры дзень! У нашым жыцці важна берагчы роднае слова, насенне дабра і ціхую радасць."
    voices = _load_config()["voice_names"]
    for voice in voices:
        subprocess.run(
            [
                "python", "-m", "liltts", "speak",
                "--checkpoint", str(final_ckpt),
                "--voice", voice,
                "--text", test_text,
                "--output", str(samples_dir / f"sample_{voice.lower()}.wav"),
            ],
            env=env,
            check=True,
        )

    onnx_out = out_dir / "model.onnx"
    subprocess.run(
        [
            "python", "-m", "liltts", "export-onnx",
            "--checkpoint", str(final_ckpt),
            "--output", str(onnx_out),
        ],
        env=env,
        check=True,
    )
    print(f"Exported {onnx_out} ({onnx_out.stat().st_size / 1e6:.2f} MB)", flush=True)
    vol.commit()


@app.function(
    image=image,
    cpu=4,
    memory=8192,
    volumes={VOL_MOUNT.as_posix(): vol},
    timeout=3600,
)
def focus_samples(acoustic_run: str = "acoustic" + FOCUS_SUFFIX, output: str = FOCUS_OUTPUT) -> None:
    """The same sentences with the logical stress on different words, and how far each word rises."""
    out_dir = VOL_WORK / output / "samples_acoustic"
    subprocess.run(
        [
            "python", "-u", "/opt/liltts-be/scripts/focus_check.py",
            str(VOL_WORK / "runs" / acoustic_run / "inference.pt"), str(out_dir),
        ],
        env=_base_env(LOCAL_WORK / "belg2p_cache.jsonl"),
        check=True,
    )
    vol.commit()


def _watch_gpu(stop: threading.Event, samples: list, metrics: Path) -> None:
    """(records the training has written, utilisation in %, memory in MiB) once a second."""
    while not stop.wait(1.0):
        found = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True,
        )
        if found.returncode == 0:
            load, used = found.stdout.strip().splitlines()[0].split(",")
            written = metrics.read_bytes().count(b"\n") if metrics.exists() else 0
            samples.append((written, float(load), float(used)))


def _bench_result(gpu: str, records: list[dict], samples: list, run_steps: int) -> dict:
    """Speed and price of the steady part: the first ``BENCH_SETTLE`` steps are left out."""
    import statistics

    settling = sum(r["step"] <= BENCH_START + BENCH_SETTLE for r in records)
    steady = records[settling:]
    speed = statistics.median(r["steps_per_second"] for r in steady)
    # The last record is written after a validation and a checkpoint, which are not training steps.
    busy = [load for written, load, _ in samples if settling <= written < len(records) - 1]
    hourly = GPU_PRICES[gpu] + BENCH_CPU * CPU_CORE_PRICE + BENCH_MEMORY / 1024 * MEMORY_GIB_PRICE
    hours = run_steps / speed / 3600
    return {"gpu": gpu, "ok": True, "steps_per_second": round(speed, 2),
            "gpu_utilisation_percent": round(statistics.mean(busy), 1) if busy else None,
            "gpu_memory_peak_gib": round(max((used for _, _, used in samples), default=0) / 1024, 1),
            "hours": round(hours, 2), "dollars": round(hours * hourly, 2)}


def _bench(gpu: str, focus_labels: bytes, steps: int, run_steps: int) -> dict:
    """Some hundred steps of the focus training on this card. Nothing is written to the volume."""
    import resource

    work = LOCAL_WORK / "bench"
    output = work / "run"
    work.mkdir(parents=True, exist_ok=True)
    _copy_if_exists(VOL_WORK / "annotations", LOCAL_WORK / "annotations", "annotations")
    feat_dir = _restore_features_tar(FEATURES_TAR, LOCAL_WORK)
    _rewrite_annotation_roots(LOCAL_WORK / "annotations", feat_dir)
    (work / "focus.json").write_bytes(focus_labels)
    _atomic_copy_file(VOL_WORK / "runs" / "acoustic" / "last.pt", work / "start_from.pt")
    # Without --lazy-read: all recordings are in memory before the first step, as in the long run after one epoch.
    command = _acoustic_command(
        Path(FOCUS_CONFIG_PATH.as_posix()), LOCAL_WORK / "annotations", output, BENCH_START + steps, learning_rate=1e-3,
        checkpoint_every=10**9, milestone_every=10**9, time_limit=900,
    ) + ["--start-from", str(work / "start_from.pt"), "--focus", str(work / "focus.json")]
    command[command.index("--report-every") + 1] = "25"

    samples: list = []
    stop = threading.Event()
    watcher = threading.Thread(target=_watch_gpu, args=(stop, samples, output / "metrics.jsonl"), daemon=True)
    log = work / "log.txt"
    watcher.start()
    try:
        with open(log, "w", encoding="utf-8") as sink:
            code = subprocess.run(command, env=_base_env(LOCAL_WORK / "belg2p_cache.jsonl"), stdout=sink,
                                  stderr=subprocess.STDOUT, timeout=1500).returncode
    except subprocess.TimeoutExpired:
        code = -1
    finally:
        stop.set()
        watcher.join()
    text = log.read_text(encoding="utf-8", errors="replace")
    if code != 0:
        print(text[-3000:], flush=True)
        reason = "out of GPU memory" if "out of memory" in text.lower() else f"training ended with code {code}"
        return {"gpu": gpu, "ok": False, "reason": reason,
                "gpu_memory_peak_gib": round(max((used for _, _, used in samples), default=0) / 1024, 1)}
    records = [json.loads(line) for line in (output / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
               if line.strip()]
    result = _bench_result(gpu, records, samples, run_steps)
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    result["memory_peak_gib"] = round(usage.ru_maxrss / 1024**2, 1)      # of the training process
    print(json.dumps(result), flush=True)
    return result


def _bench_table(results: list[dict], run_steps: int) -> str:
    lines = [f"{'GPU':6} {'steps/s':>8} {'GPU load':>9} {'GPU mem':>9} {'RAM':>8} {'hours':>6} {'price':>7}   "
             f"for {run_steps:,} steps"]
    for r in results:
        if r["ok"]:
            load = "?" if r["gpu_utilisation_percent"] is None else f"{r['gpu_utilisation_percent']:.0f} %"
            lines.append(f"{r['gpu']:6} {r['steps_per_second']:8.2f} {load:>9} {r['gpu_memory_peak_gib']:5.1f} GiB "
                         f"{r['memory_peak_gib']:4.1f} GiB {r['hours']:6.2f} {'$' + format(r['dollars'], '.2f'):>7}")
        else:
            lines.append(f"{r['gpu']:6} failed: {r['reason']}")
    good = [r for r in results if r["ok"]]
    if len(good) > 1:
        best = min(good, key=lambda r: r["dollars"])
        lines.append(f"cheapest: {best['gpu']}")
    return "\n".join(lines)


@app.function(image=image, gpu="A10G", cpu=BENCH_CPU, memory=BENCH_MEMORY, volumes={VOL_MOUNT.as_posix(): vol.read_only()},
              timeout=2400)
def bench_a10(focus_labels: bytes, steps: int, run_steps: int) -> dict:
    return _bench("A10", focus_labels, steps, run_steps)


@app.function(image=image, gpu="L40S", cpu=BENCH_CPU, memory=BENCH_MEMORY, volumes={VOL_MOUNT.as_posix(): vol.read_only()},
              timeout=2400)
def bench_l40s(focus_labels: bytes, steps: int, run_steps: int) -> dict:
    return _bench("L40S", focus_labels, steps, run_steps)


@app.function(image=image, gpu="H100", cpu=BENCH_CPU, memory=BENCH_MEMORY, volumes={VOL_MOUNT.as_posix(): vol.read_only()},
              timeout=2400)
def bench_h100(focus_labels: bytes, steps: int, run_steps: int) -> dict:
    return _bench("H100", focus_labels, steps, run_steps)


def _emotion_folder() -> Path:
    return VOL_WORK / "emotion"


def _liltts_prepare(raw: Path, features: Path, config: Path, split: str) -> None:
    env = _base_env(LOCAL_WORK / "belg2p_cache.jsonl")
    env.update({name: "1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")})
    env.update(NUMBA_THREADING_LAYER="workqueue", NUMBA_CACHE_DIR="/tmp/numba_cache", MALLOC_ARENA_MAX="2")
    for workers in (8, 4, 2, 1):
        done = subprocess.run(
            ["python", "-m", "liltts", "prepare", "--inputs", str(raw / f"{split}.jsonl"), "--output", str(features),
             "--split", split, "--config", str(config), "--workers", str(workers), "--resume"], env=env)
        if done.returncode == 0:
            return
        print(f"prepare {split} (workers={workers}) ended with code {done.returncode}", flush=True)
    raise RuntimeError(f"liltts prepare failed for {split}")


@app.function(image=image, cpu=10, memory=32768, volumes={VOL_MOUNT.as_posix(): vol}, timeout=21600)
def emotion_prepare() -> None:
    """Acoustic features of the uploaded recordings -> emotion/features.tar."""
    source, raw, features = _emotion_folder() / "raw", LOCAL_WORK / "raw", LOCAL_WORK / "features"
    expected = json.loads((source / "complete.json").read_text(encoding="utf-8"))
    raw.mkdir(parents=True, exist_ok=True)
    parts = [source / f"part-{number:02d}.tar" for number in range(expected["parts"])]
    for part in parts:
        subprocess.run(["tar", "-xf", str(part), "-C", str(raw)], check=True)
    for path in list(source.glob("*.json")) + list(source.glob("*.jsonl")):
        _atomic_copy_file(path, raw / path.name)
    found = sum(1 for _ in (raw / "audio").glob("*.flac"))
    if found != expected["recordings"]:
        raise RuntimeError(f"{found} recordings on the volume, {expected['recordings']} were sent")
    for split in ("validation", "test", "train"):
        _liltts_prepare(raw, features, raw / "config.json", split)
    _save_features_tar(features, _emotion_folder() / "features.tar")
    vol.commit()


def _voice_strengths(data: Path, voices: tuple[str, ...]) -> dict:
    """Tag strengths, measured inside each voice: the untagged speech of the same voice is their zero."""
    strengths = {}
    for voice in voices:
        own = data / "by_voice" / voice
        (own / "annotations").mkdir(parents=True, exist_ok=True)
        for name in ("config.json", "styles.json", "annotations/annotations.json"):
            shutil.copy2(data / name, own / name)
        for split in ("train", "validation", "test"):
            lines = (data / "annotations" / f"{split}.jsonl").read_text(encoding="utf-8").split("\n")
            (own / "annotations" / f"{split}.jsonl").write_text(
                "".join(line + "\n" for line in lines if line.strip() and json.loads(line)["speaker"] == voice),
                encoding="utf-8")
        subprocess.run(["python", "-u", "/opt/liltts-be/scripts/build_style_strengths.py", "--data", str(own)],
                       env=_base_env(LOCAL_WORK / "belg2p_cache.jsonl"), check=True)
        strengths.update(json.loads((own / "strengths.json").read_text(encoding="utf-8")))
    return strengths


def _choose_old_rows(rows: dict, taken: set, hours: float, held_out: int, seed: int = 20261228) -> dict:
    """{split: some rows of every voice}; ``taken`` are hashes of texts that may not occur a second time."""
    import random

    config, chosen = _load_config(), {"train": [], "validation": [], "test": []}
    frames_wanted = hours * 3600 * config["sampling_rate_hz"] / config["frame_shift_samples"]
    generator = random.Random(seed)
    for voice in sorted({row["speaker"] for row in rows["train"]}):
        for split, room in (("train", frames_wanted), ("validation", held_out)):
            own = sorted((r for r in rows[split] if r["speaker"] == voice and r["text_hash"] not in taken),
                         key=lambda r: r["id"])
            generator.shuffle(own)
            for row in own:
                if room <= 0:
                    break
                chosen[split].append(row)
                room -= row["frames"] if split == "train" else 1
    return chosen


def _mix_in_old_voices(data: Path) -> None:
    """Add a part of the first corpus to the annotations of ``data`` and pack its features for the training."""
    import hashlib

    def read(folder: Path) -> dict:
        return {split: [json.loads(line) for line in (folder / f"{split}.jsonl").read_text(encoding="utf-8").split("\n")
                        if line.strip()] for split in ("train", "validation", "test")}

    annotations, old_folder = data / "annotations", VOL_WORK / "annotations"
    new, status = read(annotations), json.loads((annotations / "annotations.json").read_text(encoding="utf-8"))
    old_status = json.loads((old_folder / "annotations.json").read_text(encoding="utf-8"))
    taken = {row["text_hash"] for part in new.values() for row in part}
    old = _choose_old_rows(read(old_folder), taken, EMOTION_OLD_HOURS, EMOTION_OLD_HELD_OUT)
    both = [status["fingerprint"], old_status["fingerprint"]]
    fingerprint = hashlib.sha256(json.dumps(both).encode()).hexdigest()
    for split in new:
        (annotations / f"{split}.jsonl").write_text(
            "".join(json.dumps({**row, "annotation": fingerprint}, ensure_ascii=False) + "\n"
                    for row in new[split] + old[split]), encoding="utf-8")
    status.update(identity={"merged": [status["identity"], old_status["identity"]]}, fingerprint=fingerprint,
                  counts={split: len(new[split]) + len(old[split]) for split in new})
    (annotations / "annotations.json").write_text(json.dumps(status, ensure_ascii=False, indent=1), encoding="utf-8")

    ids = {row["id"] for part in old.values() for row in part}
    old_focus = json.loads(_focus_labels_path(EMOTION_BASE_RUN).read_text(encoding="utf-8"))
    focus = json.loads((data / "focus.json").read_text(encoding="utf-8"))
    focus.update({key: value for key, value in old_focus.items() if key in ids})
    (data / "focus.json").write_text(json.dumps(focus), encoding="utf-8")

    work = LOCAL_WORK / "old"
    work.mkdir(parents=True, exist_ok=True)
    (work / "names.txt").write_text("".join(f"features/{r['path']}\n" for part in old.values() for r in part))
    subprocess.run(["tar", "-xf", str(FEATURES_TAR), "-C", str(work), "-T", str(work / "names.txt")], check=True)
    _save_features_tar(work / "features", _emotion_folder() / "features_old.tar")


@app.function(image=image, gpu=ANNOTATE_GPU, cpu=8, memory=32768, volumes={VOL_MOUNT.as_posix(): vol}, timeout=21600)
def emotion_annotate() -> None:
    """Alignment, focus words and tag strengths -> emotion/data."""
    from huggingface_hub import snapshot_download

    data, target = LOCAL_WORK / "data", _emotion_folder() / "data"
    data.mkdir(parents=True, exist_ok=True)
    snapshot_download("facebook/wav2vec2-lv-60-espeak-cv-ft",       # the aligner itself does not go online
                      allow_patterns=["*.json", "*.safetensors", "*.bin", "*.txt"])
    features = _restore_features_tar(_emotion_folder() / "features.tar", LOCAL_WORK)
    for name in ("config.json", "styles.json"):
        _atomic_copy_file(_emotion_folder() / "raw" / name, data / name)
    annotations, aligned = data / "annotations", _emotion_folder() / "aligned"
    _copy_if_exists(aligned, annotations, "alignment journal")
    env = _base_env(LOCAL_WORK / "belg2p_cache.jsonl")
    # The limits of scripts/build_emotion_data.sh: expressive speech aligns less surely than read speech.
    subprocess.run(
        ["python", "-m", "liltts", "annotate", "--features", str(features), "--output", str(annotations),
         "--source-revision", "belarusian-emotional-speech-2voices", "--config", str(data / "config.json"),
         "--device", "cuda", "--lowest-vowel-voicing", "0", "--longest-sound-frames", "160",
         "--lowest-symbol-probability", "0.42", "--weak-sound-share-limit", "0.32", "--resume"], env=env, check=True)
    _copy_if_exists(annotations, aligned, "alignment journal")      # as it is before the old voices are added
    vol.commit()
    subprocess.run(["python", "-u", "/opt/liltts-be/scripts/build_focus_labels.py", "--annotations", str(annotations),
                    "--output", str(data / "focus.json"), "--method", "prominence"], env=env, check=True)
    (data / "strengths.json").write_text(json.dumps(_voice_strengths(data, EMOTION_VOICES)), encoding="utf-8")
    _mix_in_old_voices(data)
    styles = json.loads((data / "styles.json").read_text(encoding="utf-8"))
    for split in ("train", "validation", "test"):
        kept: dict = {}
        for line in (annotations / f"{split}.jsonl").read_text(encoding="utf-8").split("\n"):
            if line.strip():
                row = json.loads(line)
                key = f"{row['speaker']}: {styles.get(row['id'], 'neutral')}"
                kept[key] = kept.get(key, 0) + 1
        print(split, sum(kept.values()), json.dumps(dict(sorted(kept.items(), key=lambda item: item[1]))), flush=True)
    _copy_if_exists(data, target, "emotion data")
    vol.commit()


def _place_emotion_data() -> Path:
    """Annotations, side files and features of the emotion run, on the disk of the container."""
    source, data = _emotion_folder() / "data", LOCAL_WORK / "data"
    if not (source / "strengths.json").exists():
        raise FileNotFoundError(f"missing {source}; run --stage emotion_annotate first")
    _copy_if_exists(source, data, "emotion data")
    features = _restore_features_tar(_emotion_folder() / "features.tar", LOCAL_WORK)
    _restore_features_tar(_emotion_folder() / "features_old.tar", LOCAL_WORK)       # into the same folder
    _rewrite_annotation_roots(data / "annotations", features)
    return data


def _train_emotion(steps: int, run_name: str, keep: bool) -> Path:
    data = _place_emotion_data()
    local_run, vol_run = LOCAL_WORK / "runs" / run_name, VOL_WORK / "runs" / run_name
    if keep and (vol_run / "last.pt").exists():
        _copy_if_exists(vol_run, local_run, run_name)
    local_run.mkdir(parents=True, exist_ok=True)
    # The rate halves every 30,000 steps of the total: 1.7e-3 gives 1.5e-4 at step 105,000 and 0.75e-4 at 135,000.
    command = _acoustic_command(
        data / "config.json", data / "annotations", local_run, steps, learning_rate=1.7e-3, female_oversample=1,
        checkpoint_every=2500, milestone_every=5000,
    ) + ["--styles", str(data / "styles.json"), "--focus", str(data / "focus.json"),
         "--strengths", str(data / "strengths.json"), "--loss-weights", json.dumps({"loudness_variation": 2}),
         "--validation-rows", "232", "--prefetch", "4"]
    if keep:
        command.append("--lazy-read")
    else:               # everything is in memory before the first step, as after the first epoch of the long run
        command[command.index("--report-every") + 1] = "25"
    if (local_run / "last.pt").exists():
        command += ["--resume", str(local_run / "last.pt")]
    else:
        origin = LOCAL_WORK / "start_from.pt"
        _atomic_copy_file(VOL_WORK / "runs" / EMOTION_BASE_RUN / "last.pt", origin)
        command += ["--start-from", str(origin), "--other-data", "--new-voices-from", EMOTION_DONORS]
    env = _base_env(LOCAL_WORK / "belg2p_cache.jsonl")
    listen = ["python", "-u", "/opt/liltts-be/scripts/emotion_samples.py", str(local_run / "inference.pt"),
              str(local_run / "samples"), "--voices", *EMOTION_VOICES]
    if not keep:
        subprocess.run(command, env=env, check=True)
        subprocess.run(listen, env=env, check=True)
        return local_run
    with _BackgroundAtomicSync(local_run, vol_run, interval=300.0):
        subprocess.run(command, env=env, check=True)
        subprocess.run(listen, env=env, check=True)
    return vol_run


@app.function(image=image, gpu=TRAIN_GPU, cpu=8, memory=32768, volumes={VOL_MOUNT.as_posix(): vol}, timeout=86400)
def emotion_acoustic(steps: int) -> None:
    """The acoustic model on the tagged voices and a part of the old ones, then one sample per voice and tag."""
    print(f"emotion_acoustic finished -> {_train_emotion(steps, EMOTION_RUN, keep=True)}", flush=True)


@app.function(image=image, gpu=TRAIN_GPU, cpu=8, memory=65536, volumes={VOL_MOUNT.as_posix(): vol}, timeout=21600)
def emotion_head(steps: int) -> None:
    """The mel head on the emotion run, from the head of the released model, then samples of the whole generator.

    The flow and the vocoder are those of the released model: after the focus run they did not need training.
    """
    runs = VOL_WORK / "runs"
    parts = {"acoustic": runs / EMOTION_RUN / "inference.pt", "start": runs / EMOTION_BASE_HEAD / "head.pt",
             "ceiling": runs / f"vocoder-{VOCODER_KIND}" / "vocoder-0250000.pt",
             "flow": runs / "flow" / "flow.pt", "vocoder": runs / "vocoder_gan" / "vocoder.pt"}
    missing = [str(path) for path in parts.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing on the volume: {', '.join(missing)}")
    data = _place_emotion_data()
    local = {name: LOCAL_WORK / "parts" / f"{name}.pt" for name in parts}
    for name, path in parts.items():
        _atomic_copy_file(path, local[name])
    local_run, scripts = LOCAL_WORK / "runs" / EMOTION_HEAD_RUN, "/opt/liltts-be/scripts"
    local_run.mkdir(parents=True, exist_ok=True)
    env = _base_env(LOCAL_WORK / "belg2p_cache.jsonl")
    with _BackgroundAtomicSync(local_run, runs / EMOTION_HEAD_RUN, interval=300.0):
        # Bent pitch, or the head would ignore the pitch and with it the melody of the emotions. All in memory first.
        subprocess.run(["python", "-u", f"{scripts}/train_mel_head.py", str(local["acoustic"]), str(data), str(local_run),
                        "--init", str(local["start"]), "--vocoder", str(local["ceiling"]), "--head-prosody", "bent",
                        "--strengths", str(data / "strengths.json"), "--by-voice", "--batch-frames", "18000",
                        "--max-batch", "64", "--bf16", "--steps", str(steps), "--workers", "8", "--seed", "42"],
                       env=env, check=True)
        subprocess.run(["python", "-u", f"{scripts}/attach_generator.py", "--model", str(local["acoustic"]),
                        "--flow", str(local["flow"]), "--mu", str(local_run / "head.pt"), "--vocoder", str(local["vocoder"]),
                        "--output", str(local_run / "inference.pt")], env=env, check=True)
        subprocess.run(["python", "-u", f"{scripts}/emotion_samples.py", str(local_run / "inference.pt"),
                        str(local_run / "samples"), "--voices", *EMOTION_VOICES], env=env, check=True)
    print(f"emotion_head finished -> {runs / EMOTION_HEAD_RUN}", flush=True)


@app.function(image=image, gpu=TRAIN_GPU, cpu=8, memory=65536, volumes={VOL_MOUNT.as_posix(): vol}, timeout=21600)
def emotion_vocoder(steps: int) -> None:
    """The vocoder of the released model, continued on the recordings of the emotion run: new voices, shouting."""
    base = VOL_WORK / "runs" / f"vocoder-{VOCODER_KIND}" / "last.pt"
    if not base.exists():
        raise FileNotFoundError(f"missing on the volume: {base}")
    data = _place_emotion_data()
    voices = json.loads((data / "config.json").read_text(encoding="utf-8"))["voice_names"]
    corpus = LOCAL_WORK / "vocoder_data"
    _pack_vocoder_from_features(data / "annotations", LOCAL_WORK / "features", corpus, voices)
    start = LOCAL_WORK / "parts" / "vocoder_start.pt"
    _atomic_copy_file(base, start)
    local_run, vol_run = LOCAL_WORK / "runs" / EMOTION_VOCODER_RUN, VOL_WORK / "runs" / EMOTION_VOCODER_RUN
    _copy_if_exists(vol_run, local_run, EMOTION_VOCODER_RUN)        # continues a run that was cut short
    local_run.mkdir(parents=True, exist_ok=True)
    with _BackgroundAtomicSync(local_run, vol_run, interval=300.0):
        subprocess.run(["python", "-u", "/opt/liltts-be/scripts/vocoder_train.py", str(corpus), str(local_run), "--kind",
                        VOCODER_KIND, "--init", str(start), "--steps", str(steps), "--batch", "16", "--lr", "2e-4", "--mrd", "0.1",
                        "--checkpoint-every", "2000", "--evaluate-every", "10000", "--milestone-every", "20000"],
                       env=_base_env(LOCAL_WORK / "belg2p_cache.jsonl"), check=True)
    print(f"emotion_vocoder finished -> {vol_run}", flush=True)


@app.function(image=image, gpu=TRAIN_GPU, cpu=8, memory=65536, volumes={VOL_MOUNT.as_posix(): vol}, timeout=28800)
def emotion_generator(flow_steps: int, gan_steps: int, vocoder_run: str = EMOTION_VOCODER_RUN) -> None:
    """After ``emotion_head`` and ``emotion_vocoder``: the flow, then the vocoder on what that flow draws, then samples of the whole model.

    Without the second step the vocoder gives the drawn spectrograms a metallic echo. Both are in one call, so that a
    detached run needs no computer in between. A finished flow is not trained again. With another ``vocoder_run`` to
    start from (the one of the released model) the result goes to a folder of its own.
    """
    import torch

    runs = VOL_WORK / "runs"
    vocoder = runs / vocoder_run
    result = EMOTION_GAN_RUN if vocoder_run == EMOTION_VOCODER_RUN else f"{EMOTION_GAN_RUN}-from-{vocoder_run}"
    milestones = sorted(vocoder.glob("vocoder-*.pt"))
    tempo = runs / EMOTION_RUN / "inference_tempo.pt"           # of scripts/train_tempo.py, uploaded by hand
    parts = {"acoustic": tempo if tempo.exists() else runs / EMOTION_RUN / "inference.pt", "head": runs / EMOTION_HEAD_RUN / "head.pt",
             "start": runs / "flow" / "flow.pt", "vocoder": milestones[-1] if milestones else vocoder / "vocoder-*.pt", "critics": vocoder / "last.pt"}
    missing = [str(path) for path in parts.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing on the volume: {', '.join(missing)}")
    print(f"acoustic: {parts['acoustic']}, vocoder: {parts['vocoder']}", flush=True)
    data = _place_emotion_data()
    local = {name: LOCAL_WORK / "parts" / f"{name}.pt" for name in parts}
    for name, path in parts.items():
        _atomic_copy_file(path, local[name])
    scripts, env = "/opt/liltts-be/scripts", _base_env(LOCAL_WORK / "belg2p_cache.jsonl")
    # As in upstream's run_v2.sh, with the strengths; "bent" and "matched" because of the head (scripts/bent_pitch.py).
    # Everything is read into memory first.
    common = ["--strengths", str(data / "strengths.json"), "--bf16", "--seed", "42"]
    flow_run, gan_run = LOCAL_WORK / "runs" / EMOTION_FLOW_RUN, LOCAL_WORK / "runs" / result
    for folder in (flow_run, gan_run):
        folder.mkdir(parents=True, exist_ok=True)
    flow, kept = flow_run / "flow.pt", runs / EMOTION_FLOW_RUN / "flow.pt"
    if kept.exists() and torch.load(kept, map_location="cpu", weights_only=True)["step"] >= flow_steps:
        _atomic_copy_file(kept, flow)
        print(f"flow of {kept} is finished", flush=True)
    else:
        with _BackgroundAtomicSync(flow_run, runs / EMOTION_FLOW_RUN, interval=300.0):
            subprocess.run(["python", "-u", f"{scripts}/train_flow_head.py", str(local["acoustic"]), str(data), str(flow_run),
                            "--mu", str(local["head"]), "--small", "--init", str(local["start"]), "--head-prosody", "bent",
                            "--batch-frames", "18000", "--max-batch", "64", "--eval-limit", "226", "--workers", "8",
                            "--steps", str(flow_steps), *common], env=env, check=True)
    with _BackgroundAtomicSync(gan_run, runs / result, interval=300.0):
        subprocess.run(["python", "-u", f"{scripts}/finetune_generator.py", str(local["acoustic"]), str(data), str(gan_run),
                        "--flow", str(flow), "--flow-steps", "10", "--vocoder", VOCODER_KIND, "--vocoder-init",
                        str(local["vocoder"]), "--critics", str(local["critics"]), "--head-prosody", "matched",
                        "--batch-frames", "12000", "--max-batch", "32", "--eval-limit", "226", "--mrd", "0.5", "--ssim", "0",
                        "--gvar", "0", "--lr", "1e-4", "--steps", str(gan_steps), "--checkpoint-every", "5000",
                        "--voice", EMOTION_VOICES[1], "--tags", "", "angry", "whispers", "laughing", *common],
                       env=env, check=True)
        subprocess.run(["python", "-u", f"{scripts}/attach_generator.py", "--model", str(local["acoustic"]), "--flow", str(flow),
                        "--vocoder", str(gan_run / "vocoder.pt"), "--output", str(gan_run / "inference.pt")], env=env, check=True)
        subprocess.run(["python", "-u", f"{scripts}/emotion_samples.py", str(gan_run / "inference.pt"),
                        str(gan_run / "samples"), "--voices", *EMOTION_VOICES], env=env, check=True)
    print(f"emotion_generator finished -> {runs / result}", flush=True)


@app.function(image=image, cpu=16, memory=65536, volumes={VOL_MOUNT.as_posix(): vol}, timeout=3600)
def emotion_classify(run_name: str, strengths: tuple[float, ...] = (1.0, 1.5), texts: int = 12) -> None:
    """Can the tag be told from the sound, in the recordings and in the model's speech? One process per voice and strength."""
    data = _place_emotion_data()
    model, output = LOCAL_WORK / "parts" / "classified.pt", VOL_WORK / "eval" / f"classifier-{run_name}"
    _atomic_copy_file(VOL_WORK / "runs" / run_name / "inference.pt", model)
    env = {**_base_env(LOCAL_WORK / "belg2p_cache.jsonl"), "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
    jobs = {}
    for voice in EMOTION_VOICES:
        for strength in strengths:
            name = f"{voice}-x{strength}"
            log = open(LOCAL_WORK / f"{name}.log", "w+", encoding="utf-8")
            jobs[name] = log, subprocess.Popen(
                ["python", "-u", "/opt/liltts-be/scripts/style_classifier.py", "--annotations", str(data / "annotations"),
                 "--styles", str(data / "styles.json"), "--checkpoint", str(model), "--voice", voice, "--texts", str(texts),
                 "--strength", str(strength), "--output", str(output / name)] + ["--groups"] * (strength == strengths[0]),
                env=env, stdout=log, stderr=subprocess.STDOUT)
    failed = [name for name, (_, job) in jobs.items() if job.wait()]
    for name, (log, _) in jobs.items():
        log.seek(0)
        print(f"== {name}\n{log.read()}", flush=True)
    vol.commit()
    if failed:
        raise RuntimeError(f"failed: {', '.join(failed)}")


def _emotion_trial(gpu: str, steps: int, run_steps: int) -> dict:
    """The command of the real run for some steps, with a validation and samples. Nothing goes to the volume."""
    import statistics

    metrics = LOCAL_WORK / "runs" / "trial" / "metrics.jsonl"
    samples: list = []
    stop = threading.Event()
    watcher = threading.Thread(target=_watch_gpu, args=(stop, samples, metrics), daemon=True)
    watcher.start()
    try:
        _train_emotion(EMOTION_START + steps, "trial", keep=False)
    finally:
        stop.set()
        watcher.join()
    records = [json.loads(line) for line in metrics.read_text(encoding="utf-8").splitlines() if line.strip()]
    speed = statistics.median(r["steps_per_second"] for r in records if r["step"] > EMOTION_START + BENCH_SETTLE)
    # Counted between the settling steps and the last record, which follows a validation.
    settling = sum(r["step"] <= EMOTION_START + BENCH_SETTLE for r in records)
    busy = [load for written, load, _ in samples if settling <= written < len(records) - 1]
    hours = run_steps / speed / 3600
    hourly = GPU_PRICES[gpu] + 8 * CPU_CORE_PRICE + 32 * MEMORY_GIB_PRICE
    return {"gpu": gpu, "steps_per_second": round(speed, 2), "hours": round(hours, 2),
            "dollars": round(hours * hourly, 2),
            "gpu_utilisation_percent": round(statistics.mean(busy), 1) if busy else None,
            "gpu_memory_peak_gib": round(max((used for _, _, used in samples), default=0) / 1024, 1),
            "last": {key: round(value, 4) for key, value in records[-1].items() if key.startswith(("validation_", "gradient", "loss"))}}


@app.function(image=image, gpu="L40S", cpu=8, memory=32768, volumes={VOL_MOUNT.as_posix(): vol.read_only()}, timeout=3600)
def emotion_trial_l40s(steps: int, run_steps: int) -> dict:
    return _emotion_trial("L40S", steps, run_steps)


@app.function(image=image, gpu="H100", cpu=8, memory=32768, volumes={VOL_MOUNT.as_posix(): vol.read_only()}, timeout=3600)
def emotion_trial_h100(steps: int, run_steps: int) -> dict:
    return _emotion_trial("H100", steps, run_steps)


@app.local_entrypoint()
def main(
    stage: str = "prepare",
    kirori_parts: str = "",
    max_male_hours: float = 20.0,
    acoustic_steps: int = 60000,
    female_oversample: int = 2,
    vocoder_steps: int = 250000,
    head_steps: int = 15000,
    flow_steps: int = 40000,
    gan_steps: int = 15000,
    focus_steps: int = 105000,
    bench_steps: int = 400,
    emotion_steps: int = 135000,            # a total: 30,000 more than runs/acoustic-focus
    trial_steps: int = 300,
    emotion_vocoder_steps: int = 40000,
    emotion_vocoder_run: str = EMOTION_VOCODER_RUN,
    focus_vocoder: str = "vocoder_gan",      # the released vocoder keeps the pitch; "vocoder_gan-focus" after focus_gan
    neural: bool = True,
    force_prepare: bool = False,
    force_annotate: bool = False,
) -> None:
    valid = ("all", "prepare", "annotate", "train_acoustic", "train_vocoder", "train_head", "train_flow", "finetune_gen", "export",
             "focus_bench", "focus_acoustic", "focus_samples", "focus_head", "focus_flow", "focus_gan", "focus_export",
             "emotion_prepare", "emotion_annotate", "emotion_trial", "emotion_acoustic",
             "emotion_head", "emotion_vocoder", "emotion_generator", "emotion_classify")
    if stage not in valid:
        raise ValueError(f"Unknown stage {stage!r}; choose from {valid}")

    if stage in ("all", "prepare"):
        prepare.remote(force=force_prepare, kirori_parts=kirori_parts, max_male_hours=max_male_hours)
    if stage in ("all", "annotate"):
        annotate.remote(force=force_annotate)
    if stage in ("all", "train_acoustic"):
        train_acoustic.remote(steps=acoustic_steps, female_oversample=female_oversample)
    if stage in ("all", "train_vocoder"):
        train_vocoder.remote(
            kind=VOCODER_KIND,
            init_pretrained=VOCODER_INIT_PRETRAINED,
            steps=vocoder_steps,
        )
    if stage in ("all", "train_head"):
        train_head.remote(steps=head_steps)
    if stage in ("all", "train_flow"):
        train_flow.remote(steps=flow_steps)
    if stage in ("all", "finetune_gen"):
        finetune_gen.remote(steps=gan_steps, vocoder_kind=VOCODER_KIND)
    if stage in ("all", "export"):
        export.remote(neural=neural)

    # Logical stress; "all" does not include these stages.
    acoustic, head, flow, gan = (name + FOCUS_SUFFIX for name in ("acoustic", "head", "flow", "vocoder_gan"))
    if stage == "focus_bench":
        if bench_steps < BENCH_SETTLE + 100:
            raise ValueError(f"--bench-steps must be at least {BENCH_SETTLE + 100}")
        labels, run_steps = FOCUS_LABELS.read_bytes(), focus_steps - BENCH_START
        calls = [(name, bench.spawn(labels, bench_steps, run_steps)) for name, bench in
                 (("A10", bench_a10), ("L40S", bench_l40s), ("H100", bench_h100))]
        results = []
        for name, call in calls:        # one card that fails must not hide the other's result
            try:
                results.append(call.get())
            except Exception as error:
                results.append({"gpu": name, "ok": False, "reason": f"{type(error).__name__}: {error}"})
        print(_bench_table(results, run_steps), flush=True)
    if stage == "focus_acoustic":
        # The step count goes on from 85,000 and the rate halves every 30,000 steps of it: a base of 1e-3 gives
        # 1.4e-4 at the start and 0.9e-4 at step 105,000.
        train_acoustic.remote(
            steps=focus_steps,
            learning_rate=1e-3,
            female_oversample=female_oversample,
            checkpoint_every=2500,
            run_name=acoustic,
            start_from_run="acoustic",
            focus_labels=FOCUS_LABELS.read_bytes(),
        )
    if stage == "focus_samples":
        focus_samples.remote(acoustic_run=acoustic)
    if stage == "focus_head":
        # Bent pitch: the head of the released model ignores the pitch it is given, and with it the logical stress.
        train_head.remote(steps=head_steps, acoustic_run=acoustic, run_name=head, head_prosody="bent", init_run="head")
    if stage == "focus_flow":
        train_flow.remote(steps=flow_steps, acoustic_run=acoustic, head_run=head, run_name=flow, head_prosody="bent",
                          init_run="flow")
    if stage == "focus_gan":
        finetune_gen.remote(steps=gan_steps, vocoder_kind=VOCODER_KIND, acoustic_run=acoustic, flow_run=flow, run_name=gan,
                            head_prosody="matched")
    if stage == "focus_export":
        export.remote(acoustic_run=acoustic, flow_run=flow, gan_run=focus_vocoder, output=FOCUS_OUTPUT)

    # Emotions; "all" does not include these stages.
    if stage == "emotion_prepare":
        emotion_prepare.remote()
    if stage == "emotion_annotate":
        emotion_annotate.remote()
    if stage == "emotion_trial":
        if trial_steps < BENCH_SETTLE + 100:
            raise ValueError(f"--trial-steps must be at least {BENCH_SETTLE + 100}")
        calls = [(name, trial.spawn(trial_steps, emotion_steps - EMOTION_START))
                 for name, trial in (("L40S", emotion_trial_l40s), ("H100", emotion_trial_h100))]
        for name, call in calls:        # one card that fails must not hide the other's result
            try:
                print("TRIAL", json.dumps(call.get()), flush=True)
            except Exception as error:
                print("TRIAL", name, "failed:", f"{type(error).__name__}: {error}", flush=True)
    if stage == "emotion_acoustic":
        emotion_acoustic.remote(steps=emotion_steps)
    if stage == "emotion_head":
        emotion_head.remote(steps=head_steps)
    if stage == "emotion_classify":
        emotion_classify.remote(run_name=EMOTION_RUN)
    if stage == "emotion_vocoder":
        emotion_vocoder.remote(steps=emotion_vocoder_steps)
    if stage == "emotion_generator":
        emotion_generator.remote(flow_steps=flow_steps, gan_steps=gan_steps, vocoder_run=emotion_vocoder_run)
