"""A translation spoken in the manner of a recording in another language, phrase by phrase.

Sounds, syllables and word order differ between languages, so nothing is copied frame by frame
(``dub.py`` does that for the same words). Every phrase keeps the model's own Belarusian melody and takes
from the phrase of the recording at the same place: when it is spoken and for how long, how high and how
loud it is among the other phrases, how widely the pitch moves, and where the pitch goes at the end.
"""

import math
import re
from dataclasses import dataclass

import numpy as np
import torch

from .alignment import frame_levels, silence_threshold
from .dataset import clean_pitch
from .dub import (EDGE_FRAMES, MIN_VOICED_FRAMES, _require_source_filter, predicted_counts, render, revoice, scale_counts,
                  silence_noises)
from .features import analyse
from .speak import _voice_id, add_final_mark, split_sentences
from .text import SOUNDING_IDS, VOWEL_IDS

SEMITONE = math.log(2) / 12
FASTEST, SLOWEST = 1.25, 0.8        # the tempo a phrase may get, relative to the model's own, before its length gives way
MIN_GAP_FRAMES = 12                 # 0.13 s; shorter silences are closures of stops
MIN_SOUND_FRAMES = 5                # shorter sounds between silences are clicks
KEPT_GAP_FRAMES = 8                 # a long translation may run into the pause after it, up to this
CLEAR_GAP = 0.7                     # a pause inside a phrase this near to a dividing one makes the division unsure
LONG_GAP_FRAMES = 47                # 0.5 s: a pause that must have been meant to divide
END_FRAMES = 8                      # the end of the melody is the mean of so many voiced frames
END_REACH_FRAMES = 40               # and must lie this near to the end of the phrase
MIN_SPAN_FRAMES = 30                # voiced frames needed to judge how widely the pitch moves
REGISTER_LIMIT, END_LIMIT = 7 * SEMITONE, 6 * SEMITONE
SPAN_LIMITS = (0.5, 1.8)
LOUDNESS_LIMIT = 1.4                # ln of the RMS, 12 dB


@dataclass
class Phrase:
    start: float            # seconds in the recording
    stop: float
    spoken: float           # seconds the translation takes; it begins at ``start``
    tempo: float            # 1: the model's own; larger is faster
    register: float         # semitones above the speaker's mean
    span: float             # factor on the model's own pitch movements
    ending: float           # semitones the end of the melody was moved by
    loudness: float         # dB relative to the whole recording

    @property
    def crowded(self):
        """The translation is too long for its place and had to be hurried."""
        return self.tempo > FASTEST + 0.02


@dataclass
class PhraseDub:
    samples: np.ndarray     # float32, as long as the recording
    phrases: list
    unsure: bool            # the pauses of the recording do not divide it clearly into so many phrases


def split_phrases(text):
    """The phrases of a translation: its lines, or its sentences when it is a single line."""
    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if re.search(r"\w", line)]
    return [add_final_mark(line) for line in (lines if len(lines) > 1 else split_sentences(" ".join(lines)))]


def find_phrases(silent, count):
    """([(first, stop) frame of every phrase], unsure): the recording cut at its ``count - 1`` longest pauses."""
    edges = np.flatnonzero(np.diff(np.concatenate([[1], np.asarray(silent, dtype=np.int8), [1]])))
    runs = [(int(a), int(b)) for a, b in edges.reshape(-1, 2) if b - a >= MIN_SOUND_FRAMES]
    if not runs:
        raise ValueError("no voice was found in the reference")
    gaps = [(after[0] - before[1], k) for k, (before, after) in enumerate(zip(runs, runs[1:]))
            if after[0] - before[1] >= MIN_GAP_FRAMES]
    if len(gaps) < count - 1:
        raise ValueError(f"{count} phrases in the text, but the pauses of the reference make only {len(gaps) + 1}")
    gaps.sort(key=lambda gap: (-gap[0], gap[1]))
    chosen, left = gaps[:count - 1], gaps[count - 1:]
    unsure = bool(left) and (left[0][0] >= LONG_GAP_FRAMES or bool(chosen) and left[0][0] >= CLEAR_GAP * chosen[-1][0])
    cuts = sorted(k for _, k in chosen)
    return [(runs[a][0], runs[b][1]) for a, b in zip([0] + [k + 1 for k in cuts], cuts + [len(runs) - 1])], unsure


def fit_length(own, place, room):
    """Frames for a phrase of ``own`` frames in a place of ``place`` frames, with ``room`` until the next phrase."""
    if own > FASTEST * place:
        return max(place, min(math.ceil(own / FASTEST), room))
    return min(place, max(1, math.floor(own / SLOWEST)))


# --- what a phrase of the recording is like --------------------------------------------------------------

@dataclass
class Manner:
    pitch: np.ndarray       # ln(F0 / 200 Hz) of the reliable frames
    end: float              # mean pitch of the last of them, or None
    level: float            # ln RMS over the frames that are not silent


def root_level(samples):
    """ln RMS of a stretch of sound."""
    return 0.5 * math.log(float(np.mean(np.square(samples, dtype=np.float64))) + 1e-12)


def measure_manner(samples, silent, config):
    measured = analyse(samples, config)[2]
    curve, reliable = clean_pitch(measured[:, 0], measured[:, 1])
    where = np.flatnonzero(reliable > 0.5)
    near = len(where) >= MIN_VOICED_FRAMES and len(curve) - where[-1] <= END_REACH_FRAMES
    heard = np.repeat(~np.asarray(silent, dtype=bool), config.frame_shift_samples)
    return Manner(curve[where], float(curve[where[-END_FRAMES:]].mean()) if near else None,
                  root_level(samples[heard] if heard.any() else samples))


def _speech(ids, counts, device):
    return torch.tensor([n in SOUNDING_IDS for n in ids], device=device).repeat_interleave(
        torch.as_tensor(counts, device=device))


def _tail_start(ids, stress, counts):
    """The frame where the last stressed vowel begins: from there on the end of a phrase is heard."""
    vowels = [k for k, n in enumerate(ids) if n in VOWEL_IDS]
    stressed = [k for k in vowels if stress[k]] or vowels or [0]
    return int(sum(counts[:stressed[-1]]))


def adapted_prosody(own, ids, stress, counts, centre, span, end):
    """(prosody [T, 3], semitones the end was moved by): the model's own melody of a phrase, moved and widened.

    ``centre`` is the mean pitch the phrase shall have, ``end`` where its melody shall finish
    relative to that (None: where it does by itself).
    """
    speech = _speech(ids, counts, own.device)
    voiced = (own[:, 1] > 0) & speech
    if not bool(voiced.any()):
        return own, 0.0
    pitch = centre + (own[:, 0] - own[voiced, 0].mean()) * span
    moved = 0.0
    if end is not None:
        places = torch.nonzero(voiced)[:, 0]
        last = int(places[-1])
        moved = centre + end - float(pitch[places[-END_FRAMES:]].mean())
        moved = min(max(moved, -END_LIMIT), END_LIMIT)
        begin = max(min(_tail_start(ids, stress, counts), last - END_FRAMES), 0)
        along = (torch.arange(len(pitch), device=own.device) - begin) / max(last - END_FRAMES / 2 - begin, 1)
        pitch = pitch + moved * along.clamp(0.0, 1.0)
    return torch.stack((pitch, own[:, 1], own[:, 2]), dim=1), moved / SEMITONE


def dub_phrases(model, phrases, voice, reference, vocoder=None, pitch_shift=0.0, seed=0):
    """Speak ``phrases`` (a list of Phonemes) at the places and in the manner of those of ``reference``."""
    config = model.config
    shift, rate = config.frame_shift_samples, config.sampling_rate_hz
    _require_source_filter(model)
    _voice_id(model, voice)
    if not phrases:
        raise ValueError("there are no phrases to speak")
    if vocoder is not None and (vocoder.config.source_filter or vocoder.config.sampling_rate_hz != rate):
        raise ValueError("the vocoder must be a neural checkpoint of the same sampling rate")
    for phonemes in phrases:
        if len(phonemes) > config.symbol_limit:
            raise ValueError(f"{len(phonemes)} symbols in one utterance, the limit is {config.symbol_limit}")
    if not np.isfinite(pitch_shift):
        raise ValueError("the pitch shift must be finite")
    reference = np.asarray(reference, dtype=np.float32)
    if reference.ndim != 1 or not np.isfinite(reference).all():
        raise ValueError("the reference must be one channel of finite samples")
    frames = -(-len(reference) // shift)
    if frames < 2 or not reference.any():
        raise ValueError("no voice was found in the reference")

    padded = np.pad(reference, (0, frames * shift - len(reference)))
    levels = frame_levels(padded, frames, shift)

    def voiced(first, stop):
        first = max(first - END_FRAMES, 0)      # some sound around it for the pitch tracker
        measured = analyse(padded[first * shift:(stop + END_FRAMES) * shift], config)[2]
        return clean_pitch(measured[:, 0], measured[:, 1])[1] > 0.5

    silent = silence_noises(levels < silence_threshold(levels), voiced)
    places, unsure = find_phrases(silent, len(phrases))
    manners = [measure_manner(padded[a * shift:b * shift], silent[a:b], config) for a, b in places]
    heard = np.concatenate([manner.pitch for manner in manners])
    if len(heard) < MIN_VOICED_FRAMES:
        raise ValueError("no voice with a measurable pitch was found in the reference")
    speaker_pitch, speaker_level = heard.mean(), np.mean([manner.level for manner in manners])

    # The model's own reading gives the lengths, and the usual pitch of the voice.
    readings, lengths = [], []
    for phonemes in phrases:
        counts = predicted_counts(model, phonemes, voice)
        inner = [k for k, n in enumerate(phonemes.ids) if n in SOUNDING_IDS]
        lengths.append(sum(counts[inner[0]:inner[-1] + 1]))
        if sum(counts) > config.frame_limit:
            counts = scale_counts(phonemes.ids, counts, config.frame_limit - 2 * EDGE_FRAMES)
        readings.append(render(model, phonemes, voice, counts, seed=seed)[1:])
    pitches = []
    for phonemes, (counts, own) in zip(phrases, readings):
        speech = _speech(phonemes.ids, counts, own.device)
        pitches.append(own[speech & (own[:, 1] > 0), 0])
    voice_pitch = float(torch.cat(pitches).mean())

    spoken, results = [], []
    for k, (phonemes, (first, stop), manner) in enumerate(zip(phrases, places, manners)):
        counts, own = readings[k]
        sounds = [n for n, symbol in enumerate(phonemes.ids) if symbol in SOUNDING_IDS]
        length = lengths[k]
        room = places[k + 1][0] - KEPT_GAP_FRAMES if k + 1 < len(places) else frames
        target = fit_length(length, stop - first, room - first)
        counts = scale_counts(phonemes.ids, counts, target)

        register = float(np.clip(manner.pitch.mean() - speaker_pitch, -REGISTER_LIMIT, REGISTER_LIMIT)) \
            if len(manner.pitch) >= MIN_VOICED_FRAMES else 0.0
        own_span = float(pitches[k].std()) if len(pitches[k]) >= MIN_SPAN_FRAMES else 0.0
        span = float(np.clip(manner.pitch.std() / own_span, *SPAN_LIMITS)) \
            if own_span > 0 and len(manner.pitch) >= MIN_SPAN_FRAMES else 1.0
        end = None if manner.end is None else manner.end - float(manner.pitch.mean())
        loudness = float(np.clip(manner.level - speaker_level, -LOUDNESS_LIMIT, LOUDNESS_LIMIT))
        moved = []

        def adapt(own):
            prosody, by = adapted_prosody(own, phonemes.ids, phonemes.stress, counts,
                                          voice_pitch + pitch_shift + register, span, end)
            moved.append(by)
            return prosody

        samples = render(model, phonemes, voice, counts, adapt, seed + k)[0]
        if vocoder is not None:
            samples = revoice(vocoder, samples)
        if not np.isfinite(samples).all():
            raise RuntimeError("the model produced samples that are not finite")
        edge = EDGE_FRAMES if sounds[0] > 0 else 0
        spoken.append((samples, (first - edge) * shift, root_level(samples[edge * shift:(edge + target) * shift]), loudness))
        results.append(Phrase(first * shift / rate, stop * shift / rate, target * shift / rate, length / target,
                              register / SEMITONE, span, moved[0], loudness * 20 / math.log(10)))

    # The loudness of a phrase is set on its sound: the acoustic stage follows the energy it is given only loosely.
    voice_level = np.mean([level for _, _, level, _ in spoken])
    output = np.zeros(len(reference) + shift, dtype=np.float32)
    for samples, at, level, loudness in spoken:
        samples = samples[max(-at, 0):] * np.float32(math.exp(voice_level + loudness - level))
        at = max(at, 0)
        samples = samples[:len(output) - at]
        output[at:at + len(samples)] += samples
    return PhraseDub(output[:len(reference)], results, unsure)
