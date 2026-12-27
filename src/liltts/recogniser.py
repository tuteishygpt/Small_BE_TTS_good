"""The phonetic recogniser used for annotation (Mode B Belarusian CTC mapping).

It is an annotation tool only: none of its weights or outputs enter the speech model.
"""

import json
import math
from pathlib import Path

import numpy as np
import torch

from .be_ipa_map import (
    LV60_ALIGNER_MAP,
    LV60_UNK_FALLBACK,
    collapse_mode_b_spans,
    expand_phones_for_aligner,
)
from .text import SOUNDING_IDS, SYMBOLS, UNKNOWN

NAME = "facebook/wav2vec2-lv-60-espeak-cv-ft"
RATE_HZ = 16000
FRAME_SECONDS = 0.02            # 320 samples
FRAME_MIDDLE_SECONDS = 0.0125   # middle of a frame's 400-sample field lies 200 samples after its start


def check_vocabulary(vocabulary):
    """Verify every Belarusian phoneme maps to existing CTC tokens in ``vocabulary``."""
    missing = []
    for n in sorted(SOUNDING_IDS):
        sym = SYMBOLS[n]
        seq = LV60_UNK_FALLBACK if sym == UNKNOWN else LV60_ALIGNER_MAP.get(sym)
        if seq is None or any(tok not in vocabulary for tok in seq):
            missing.append(sym)
    if missing:
        raise ValueError(f"the recogniser has no label mapping for: {' '.join(missing)}")


def label_ids(vocabulary):
    """Validate vocabulary and return the Mode B label map for Belarusian."""
    check_vocabulary(vocabulary)
    return {sym: list(seq) for sym, seq in LV60_ALIGNER_MAP.items()}


class Recogniser:
    """The wav2vec 2.0 CTC model of the local hub cache. Weights are read on first use."""

    def __init__(self, name=NAME, device="cuda", cache_dir=None):
        from huggingface_hub import hf_hub_download
        from transformers import AutoConfig

        self._source = dict(cache_dir=cache_dir, local_files_only=True)
        vocabulary = Path(hf_hub_download(name, "vocab.json", **self._source))
        self.name, self.device = name, torch.device(device)
        self.revision = vocabulary.parent.name
        self.vocabulary = json.loads(vocabulary.read_text(encoding="utf-8"))
        self.blank = AutoConfig.from_pretrained(name, **self._source).pad_token_id
        self._model = None

    def logits(self, samples):
        """Normalised 16 kHz float32 samples -> float32 logits [frames, labels]."""
        if self._model is None:
            from transformers import Wav2Vec2ForCTC

            model = Wav2Vec2ForCTC.from_pretrained(self.name, **self._source).eval().to(self.device)
            self._model = model.half() if self.device.type == "cuda" else model
        batch = torch.from_numpy(samples).unsqueeze(0).to(self.device, next(self._model.parameters()).dtype)
        with torch.no_grad():
            return self._model(batch).logits[0].float()

    def release(self):
        self._model = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


def load(device):
    return Recogniser(NAME, device)


def posteriors(recogniser, wave, rate):
    """Log-probabilities [recogniser frames, labels] (float32, CPU) for a waveform at ``rate`` Hz."""
    from scipy.signal import resample_poly

    divisor = math.gcd(rate, RATE_HZ)
    samples = resample_poly(np.asarray(wave, dtype=np.float64), RATE_HZ // divisor, rate // divisor)
    samples = (samples - samples.mean()) / np.sqrt(samples.var() + 1e-7)
    logits = recogniser.logits(samples.astype(np.float32))
    return torch.log_softmax(logits.float(), dim=-1).cpu()


__all__ = [
    "NAME",
    "RATE_HZ",
    "FRAME_SECONDS",
    "FRAME_MIDDLE_SECONDS",
    "Recogniser",
    "check_vocabulary",
    "label_ids",
    "load",
    "posteriors",
    "expand_phones_for_aligner",
    "collapse_mode_b_spans",
]
