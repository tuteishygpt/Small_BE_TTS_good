"""Prepare extra FEMALE1 dataset in parallel with main `prepare`:
    fosters/astryd_lindgren_braty_lvinae_sertsa_output_original

Writes `/vol/small_be_tts_good/features_female_extra.tar` (separate file, so it
never conflicts with the running `small-be-tts-good` app writing `features.tar`).
"""

from __future__ import annotations

import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess

import modal

APP_NAME = "small-be-tts-good-extra-female"
VOLUME_NAME = "small-be-tts-good"
PROJECT_NAME = "small_be_tts_good"
EXTRA_REPO = "fosters/astryd_lindgren_braty_lvinae_sertsa_output_original"

VOL_MOUNT = Path("/vol")
VOL_WORK = VOL_MOUNT / PROJECT_NAME
LOCAL_WORK = Path("/tmp") / "extra_female"
EXTRA_TAR = VOL_WORK / "features_female_extra.tar"

REPO_ROOT = Path(__file__).resolve().parent
REMOTE_CONFIG_PATH = PurePosixPath("/opt/liltts-be/config_be.json")

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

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
        ignore=[".git", "__pycache__", "*.pyc", ".pytest_cache", "runs", "onnx", "samples", "belg2p_cache.jsonl", "wheels", "rust/target", "target", "train_modal.py", "prepare_female_extra.py"],
    )
    .run_commands(
        "pip install /opt/liltts-be/rust",
        "pip install --no-deps -e /opt/liltts-be",
        _SMOKE_TEST_CMD,
    )
)


@app.function(
    image=image,
    cpu=16,
    memory=65536,
    volumes={VOL_MOUNT.as_posix(): vol},
    timeout=14400,
)
def prepare_extra(force: bool = False) -> None:
    import hashlib
    import io
    import math
    import random
    import re
    from collections import defaultdict

    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import HfApi, hf_hub_download
    from scipy.signal import resample_poly

    from liltts.belg2p_backend import needs_normalization

    if (not force) and EXTRA_TAR.exists():
        print(f"{EXTRA_TAR} already exists on volume; skipping.", flush=True)
        return

    VOL_WORK.mkdir(parents=True, exist_ok=True)
    LOCAL_WORK.mkdir(parents=True, exist_ok=True)

    cfg_data = json.loads(Path(REMOTE_CONFIG_PATH.as_posix()).read_text(encoding="utf-8"))
    cfg_path = LOCAL_WORK / "config_be.json"
    cfg_path.write_text(json.dumps(cfg_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    sr_target = int(cfg_data.get("sampling_rate_hz", 24000))

    raw_dir = LOCAL_WORK / "raw_dataset"
    wav_dir = raw_dir / "wav24k"
    wav_dir.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    shards = sorted(f for f in api.list_repo_files(EXTRA_REPO, repo_type="dataset") if f.endswith(".parquet"))
    print(f">>> {EXTRA_REPO}: {len(shards)} parquet shard(s)", flush=True)

    seen_hashes: set[str] = set()
    items: list[dict] = []
    not_readable: list[dict] = []
    stats: dict[str, int] = defaultdict(int)
    total_sec = 0.0

    for shard_name in shards:
        parquet_path = hf_hub_download(repo_id=EXTRA_REPO, filename=shard_name, repo_type="dataset")
        tbl = pq.read_table(parquet_path, columns=["audio", "text"])
        for aud, txt in zip(tbl["audio"].to_pylist(), tbl["text"].to_pylist()):
            txt = re.sub(r"\s+", " ", (txt or "")).strip()
            if not txt or len(txt) > 350:
                stats["bad_text"] += 1
                continue
            th = hashlib.sha256(txt.encode("utf-8")).hexdigest()
            if th in seen_hashes:
                stats["dup_text"] += 1
                continue
            problem = needs_normalization(txt)
            if problem is not None:
                reason, piece = problem
                not_readable.append({"voice_id": "FEMALE1", "reason": reason, "piece": piece, "text": txt, "normalized": None})
                stats[f"needs_normalization:{reason}"] += 1
                continue

            raw_bytes = aud["bytes"] if isinstance(aud, dict) else aud
            wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            if not np.isfinite(wav).all() or not wav.size:
                stats["bad_audio"] += 1
                continue
            if sr != sr_target:
                g = math.gcd(sr, sr_target)
                wav = resample_poly(wav, sr_target // g, sr // g).astype(np.float32)
            peak = float(np.max(np.abs(wav)))
            if peak > 0.99:
                wav = wav * (0.99 / peak)
            dur = len(wav) / float(sr_target)
            rms = float(np.sqrt(np.mean(wav ** 2)))
            if dur < 0.5 or dur > 20.0 or rms < 1e-5:
                stats["bad_dur_or_silence"] += 1
                continue

            seen_hashes.add(th)
            total_sec += dur
            uid = f"female1_ext_{len(items) + 1:06d}"
            sf.write(wav_dir / f"{uid}.wav", wav, sr_target, subtype="PCM_16")
            items.append({
                "id": uid,
                "audio": f"wav24k/{uid}.wav",
                "text": txt,
                "voice_id": "FEMALE1",
            })
        print(f"    after {shard_name}: {len(items)} clips ({total_sec / 3600:.2f} h)", flush=True)

    rng = random.Random(20261227)
    rng.shuffle(items)
    n_val = min(40, max(8, int(round(len(items) * 0.03))))
    n_test = min(40, max(8, int(round(len(items) * 0.03))))
    splits = {
        "validation": items[:n_val],
        "test": items[n_val : n_val + n_test],
        "train": items[n_val + n_test :],
    }

    for sp, sp_items in splits.items():
        mp = raw_dir / f"{sp}.jsonl"
        with mp.open("w", encoding="utf-8") as f:
            for item in sp_items:
                f.write(json.dumps({**item, "split": sp}, ensure_ascii=False) + "\n")

    with (VOL_WORK / "needs_normalization_female_extra.jsonl").open("w", encoding="utf-8") as f:
        for rec in not_readable:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print("Skipped stats:", dict(stats), flush=True)
    print(f"Splits: train={len(splits['train'])}, val={len(splits['validation'])}, test={len(splits['test'])}", flush=True)

    features_dir = LOCAL_WORK / "features_female_extra"
    env = os.environ.copy()
    env["PYTHONPATH"] = "/opt/liltts-be/src:/opt/liltts-be/scripts"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMBA_NUM_THREADS"] = "1"

    for sp in ("validation", "test", "train"):
        print(f">>> liltts prepare (female extra): {sp}", flush=True)
        subprocess.run(
            [
                "python", "-m", "liltts", "prepare",
                "--inputs", str(raw_dir / f"{sp}.jsonl"),
                "--output", str(features_dir),
                "--split", sp,
                "--transcript-column", "text",
                "--voice-column", "voice_id",
                "--config", str(cfg_path),
                "--workers", "8",
                "--resume",
            ],
            env=env,
            check=True,
        )

    shutil.rmtree(raw_dir, ignore_errors=True)
    (features_dir / ".complete").write_text("ok\n", encoding="utf-8")

    tmp_tar = EXTRA_TAR.with_suffix(".tar.tmp")
    subprocess.run(["tar", "-cf", str(tmp_tar), "-C", str(features_dir.parent), features_dir.name], check=True)
    os.replace(tmp_tar, EXTRA_TAR)
    print(f"Saved {EXTRA_TAR} ({EXTRA_TAR.stat().st_size / 1e9:.2f} GB)", flush=True)
    vol.commit()


@app.local_entrypoint()
def main(force: bool = False) -> None:
    prepare_extra.remote(force=force)
