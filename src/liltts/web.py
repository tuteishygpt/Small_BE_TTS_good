"""Web export stub for liltts-be.

The Ukrainian word-stress dictionary packer is not applicable to BelG2P; use
``liltts export-onnx`` for ONNX Runtime deployment (or wire BelG2P on the backend /
a prebuilt Belarusian dictionary on the client).
"""

from pathlib import Path

import numpy as np
import time

from .export import DEFAULT_OPSET, export_onnx, input_names, write_json
from .text import phonemize

CHECK_TEXT = "Добры дзень! Гэта праверка сінтэзу маўлення."


def check_graph(path, model):
    """Speak a fixed Belarusian sentence through ONNX Runtime; returns (elapsed_s, audio_s)."""
    import onnxruntime

    phonemes = phonemize(CHECK_TEXT)
    feed = {
        "tokens": np.array([phonemes.ids], dtype=np.int64),
        "stress": np.array([phonemes.stress], dtype=np.int64),
        "voice": np.zeros(1, dtype=np.int64),
        "speed": np.ones(1, dtype=np.float32),
        "pitch_shift": np.zeros(1, dtype=np.float32),
        "pitch_range": np.ones(1, dtype=np.float32),
        "style": np.ones(1, dtype=np.int64),
        "style_strength": np.ones(1, dtype=np.float32),
        "style_weights": np.zeros((1, len(model.config.style_names) + 1), dtype=np.float32),
    }
    feed["focus"] = np.full_like(feed["tokens"], -1)
    feed["focus_strength"] = np.ones(1, dtype=np.float32)
    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    started = time.perf_counter()
    audio = session.run(["audio"], {name: feed[name] for name in input_names(model)})[0][0]
    elapsed = time.perf_counter() - started
    seconds = len(audio) / model.config.sampling_rate_hz
    if not np.isfinite(audio).all() or np.abs(audio).max(initial=0.0) < 0.01 or seconds < 1.0:
        raise RuntimeError(f"the exported graph failed its check ({seconds:.2f} s of audio)")
    return elapsed, seconds


def export_web(checkpoint, output, rebuild_stress=False, stress_corpus=(), opset=DEFAULT_OPSET):
    del rebuild_stress, stress_corpus
    raise NotImplementedError(
        "export-web is not yet wired to BelG2P in the browser; use `liltts export-onnx` instead."
    )


__all__ = ["CHECK_TEXT", "check_graph", "export_onnx", "export_web", "write_json"]
