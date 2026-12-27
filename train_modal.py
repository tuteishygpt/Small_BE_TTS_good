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

# Texts with numbers, abbreviations or acronyms ("15", "руб.", "ЗША") are skipped by `prepare` and listed in
# needs_normalization.jsonl on the volume. True: Gemini writes them out in words instead.
# THIS SENDS THESE TEXTS TO GOOGLE. It needs the key first:
#     modal secret create gemini-api-key GEMINI_API_KEY=...
NORMALIZE_WITH_GEMINI = False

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
        ignore=[".git", "__pycache__", "*.pyc", ".pytest_cache", "runs", "onnx", "samples", "belg2p_cache.jsonl", "wheels", "rust/target", "target", "train_modal.py"],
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


@app.function(
    image=image,
    gpu=TRAIN_GPU,
    cpu=8,
    memory=65536,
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
) -> None:
    """Train Looped Transformer v2 acoustic model (source-filter stage + critics)."""
    LOCAL_WORK.mkdir(parents=True, exist_ok=True)
    for sub in ("config_be.json", "belg2p_cache.jsonl", "annotations"):
        _copy_if_exists(VOL_WORK / sub, LOCAL_WORK / sub, sub)
    feat_dir = _restore_features_tar(FEATURES_TAR, LOCAL_WORK)

    cfg_path = LOCAL_WORK / "config_be.json"
    ann_dir = LOCAL_WORK / "annotations"
    _rewrite_annotation_roots(ann_dir, feat_dir)

    local_run = LOCAL_WORK / "runs" / run_name
    vol_run = VOL_WORK / "runs" / run_name
    _copy_if_exists(vol_run, local_run, run_name)
    local_run.mkdir(parents=True, exist_ok=True)
    vol_run.mkdir(parents=True, exist_ok=True)

    cmd = [
        "python", "-u", "-m", "liltts", "train",
        "--train", str(ann_dir / "train.jsonl"),
        "--validation", str(ann_dir / "validation.jsonl"),
        "--config", str(cfg_path),
        "--output", str(local_run),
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
        "--lazy-read",
        "--seed", "42",
    ]
    if female_oversample > 1:
        cmd += ["--oversample", json.dumps({"female1_": female_oversample})]
    last_ckpt = local_run / "last.pt"
    if last_ckpt.exists():
        cmd += ["--resume", str(last_ckpt)]
        print(f"Resuming acoustic training from {last_ckpt}", flush=True)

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
) -> None:
    """Train coarse L1 MelStage (256x4) on frozen acoustic states."""
    LOCAL_WORK.mkdir(parents=True, exist_ok=True)
    for sub in ("belg2p_cache.jsonl", "annotations"):
        _copy_if_exists(VOL_WORK / sub, LOCAL_WORK / sub, sub)
    feat_dir = _restore_features_tar(FEATURES_TAR, LOCAL_WORK)
    _rewrite_annotation_roots(LOCAL_WORK / "annotations", feat_dir)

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
        "--head-prosody", "own",
        "--batch-frames", "18000",
        "--max-batch", "64",
        "--eval-limit", "128",
        "--bf16",
        "--no-warmup",
        "--steps", str(steps),
        "--workers", "8",
        "--seed", "42",
    ]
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
) -> None:
    """Train compact ~2.58M SmallFlowDecoder on frozen acoustic model + L1 mu hint."""
    LOCAL_WORK.mkdir(parents=True, exist_ok=True)
    for sub in ("belg2p_cache.jsonl", "annotations"):
        _copy_if_exists(VOL_WORK / sub, LOCAL_WORK / sub, sub)
    feat_dir = _restore_features_tar(FEATURES_TAR, LOCAL_WORK)
    _rewrite_annotation_roots(LOCAL_WORK / "annotations", feat_dir)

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
        "--head-prosody", "own",
        "--batch-frames", "18000",
        "--max-batch", "64",
        "--eval-limit", "128",
        "--bf16",
        "--no-warmup",
        "--steps", str(steps),
        "--workers", "8",
        "--seed", "42",
    ]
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
) -> None:
    """Fine-tune Vocos 384x8 GAN on frozen SmallFlowDecoder log-mel predictions (--mrd 0.5)."""
    LOCAL_WORK.mkdir(parents=True, exist_ok=True)
    for sub in ("config_be.json", "belg2p_cache.jsonl", "annotations"):
        _copy_if_exists(VOL_WORK / sub, LOCAL_WORK / sub, sub)
    feat_dir = _restore_features_tar(FEATURES_TAR, LOCAL_WORK)
    _rewrite_annotation_roots(LOCAL_WORK / "annotations", feat_dir)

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
        "--head-prosody", "own",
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
) -> None:
    """Attach SmallFlow + Vocos 384x8 GAN, synthesize Belarusian samples, and export ONNX."""
    LOCAL_WORK.mkdir(parents=True, exist_ok=True)
    _copy_if_exists(VOL_WORK / "belg2p_cache.jsonl", LOCAL_WORK / "belg2p_cache.jsonl")
    env = _base_env(LOCAL_WORK / "belg2p_cache.jsonl")

    ac_ckpt = VOL_WORK / "runs" / acoustic_run / "inference.pt"
    final_ckpt = VOL_WORK / "inference.pt"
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

    samples_dir = VOL_WORK / "samples"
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

    onnx_out = VOL_WORK / "model.onnx"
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
    neural: bool = True,
    force_prepare: bool = False,
    force_annotate: bool = False,
) -> None:
    valid = ("all", "prepare", "annotate", "train_acoustic", "train_vocoder", "train_head", "train_flow", "finetune_gen", "export")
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
