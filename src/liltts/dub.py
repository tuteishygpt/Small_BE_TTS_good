"""A text spoken with the prosody of a reference recording of the same words.

The frame counts, the pitch curve and the loudness of the recording replace the model's own
predictions. The waveform comes from the source-filter stage, which follows a given pitch
exactly; a neural checkpoint may then render it once more through its wave stage, for sound.
(The flow stage is left out: it was trained on the model's own pitch only and ignores another one.)

The symbols are placed in the recording without a recogniser: the model speaks the text itself,
where every boundary is known, and that speech is warped onto the recording. Pauses are not
warped: the speaker may pause where the model does not, so the speech between the clear pauses of
the recording is matched with whole numbers of words.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch

from .alignment import _pause_owner, frame_levels, silence_threshold
from .dataset import clean_pitch
from .features import analyse
from .network import (ENERGY_BOUNDS, PITCH_RANGE_RANGE, TooManyFrames, conditioning, frame_counts, frame_layout,
                      seeded_noise, voice_vowels)
from .speak import _voice_id
from .text import SOUNDING_IDS

ALIGN_PASSES = 3            # each pass speaks with the frames and pitch found by the one before
CEPSTRA = 16
MIN_PAUSE_FRAMES = 7        # as in the annotation of the training data
MIN_VOICED_FRAMES = 10
EDGE_FRAMES = 10            # silence spoken before and after a text whose frames are stretched
CLEAR_PAUSE_FRAMES = 20     # 0.21 s: longer than the closure of any stop, so it stands between words
NOISE_FRAMES = 60           # an unvoiced sound between pauses up to this long is a click or a breath, not a word
NOISE_GAP_FRAMES = 12       # silence that separates such a sound from others
WORD_END_FRAMES = 20        # this near after speech it may be the last consonant of a word
VOICED_RUN_FRAMES = 4
CUT_CHOICES = 9             # word boundaries tried for every pause
MISSED_PAUSE_COST = 40.0    # for a pause left inside a word, in units of the warping cost
WAVE_STAGE_LOG_FLOOR = 1e-7     # of the log-mel the wave stage was trained on
# Cost of the warping relative to that of the same speech reversed in time, which makes it independent of
# the voice and the microphone. Measured on 21 live recordings: 0.75 - 0.93 when the text is what was said,
# 0.94 and more for another text. Text that is half right (0.84 - 1.0) or noise 15 dB below the voice
# (0.82 - 0.98) may fall on either side.
DOUBTFUL_COST = 0.935


@dataclass
class Dub:
    samples: np.ndarray         # float32, exactly as long as the recording
    counts: list                # frames of every symbol
    prosody: np.ndarray         # [T, 3] pitch, voicing, energy the acoustic stage was given
    cost: float                 # how far the recording is from the text, relative; None when the frames were given

    @property
    def doubtful(self):
        return self.cost is not None and self.cost > DOUBTFUL_COST


def read_reference(path, rate, start=0.0, stop=None):
    """Mono float32 samples at ``rate`` from a stretch (in seconds) of a sound file."""
    import soundfile

    if start < 0 or (stop is not None and stop <= start):
        raise ValueError("the stretch of the reference must begin at 0 or later and end after its beginning")
    with soundfile.SoundFile(str(path)) as sound:
        own = sound.samplerate
        first = round(start * own)
        if first >= len(sound):
            raise ValueError(f"the reference is only {len(sound) / own:.2f} s long")
        sound.seek(first)
        samples = sound.read(-1 if stop is None else round(stop * own) - first, dtype="float32", always_2d=True)
    samples = samples.mean(axis=1)
    if own != rate:
        import librosa

        samples = librosa.resample(samples, orig_sr=own, target_sr=rate)
    return samples


# --- the model with given frames and prosody ---------------------------------------------------

def _tensors(model, phonemes, voice):
    device = next(model.parameters()).device
    return (torch.tensor([phonemes.ids], device=device), torch.tensor([phonemes.stress], device=device),
            torch.tensor([_voice_id(model, voice)], device=device))


def _require_source_filter(model):
    if not model.config.source_filter:
        raise ValueError("the prosody of a recording is followed by a source-filter checkpoint only "
                         "(checkpoints/acoustic/inference.pt); a neural one can only be the vocoder")


@torch.no_grad()
def render(model, phonemes, voice, counts=None, prosody=None, seed=0):
    """One utterance of a source-filter model -> (samples, frame counts, prosody [T, 3]).

    ``counts`` replaces the predicted frames; ``prosody`` is a function that receives the model's own
    prosody [T, 3] and returns the one to speak with.
    """
    _require_source_filter(model)
    ids, stress, speaker = _tensors(model, phonemes, voice)
    if model.has_focus or model.has_styles:
        raise ValueError("models with styles or a focus stage are not supported here")
    h = model.text_stage(ids, stress, speaker, None, 1.0)
    if counts is None:
        counts = frame_counts(model.timing_stage(h), model.sounding[ids], 1.0)
    else:
        counts = torch.as_tensor(counts, dtype=torch.long, device=ids.device).view(1, -1)
    total = int(counts.sum())
    if total > model.config.frame_limit:
        seconds = model.config.frame_limit * model.config.frame_shift_samples / model.config.sampling_rate_hz
        raise TooManyFrames(f"{total} frames in an utterance, the limit is {model.config.frame_limit} ({seconds:.0f} s)")
    ends, source, _ = frame_layout(counts)
    g, own = model.prosody_stage(model.frame_stage(h, counts, ends, source, speaker, None, 1.0))
    own = voice_vowels(own, model.vowel[ids].gather(1, source))
    if prosody is not None:
        own = prosody(own[0]).unsqueeze(0)
    condition, _ = conditioning(own, 0.0)
    states = model.acoustic_stage(g, condition, voice=speaker)
    frames = counts.sum(1)
    noise = seeded_noise(frames * model.config.frame_shift_samples, seed).to(ids.device)
    wave = model.source_filter_stage(states, model.pitch_hz(own[..., 0]), frames, noise)[0]
    return wave.float().cpu().numpy(), counts[0].tolist(), own[0]


@lru_cache(maxsize=2)
def _mel_filters(rate, size, bands):
    import librosa

    return torch.from_numpy(librosa.filters.mel(sr=rate, n_fft=size, n_mels=bands, htk=True, norm=None))


@torch.no_grad()
def revoice(vocoder, samples):
    """The same speech rendered by the wave stage of a neural model; whole frames keep their length."""
    config = vocoder.config
    if config.source_filter:
        raise ValueError("the vocoder must be a neural checkpoint")
    stage = vocoder.wave_stage
    wave = torch.from_numpy(np.asarray(samples, dtype=np.float32)).to(stage.window.device)
    spectrum = torch.stft(wave, config.wave_fft_size, hop_length=config.frame_shift_samples, window=stage.window,
                          center=True, pad_mode="reflect", return_complex=True).abs()
    filters = _mel_filters(config.sampling_rate_hz, config.wave_fft_size, config.mel_band_count).to(spectrum)
    mel = (filters @ spectrum).clamp(min=WAVE_STAGE_LOG_FLOOR).log().T
    return stage.render(mel).float().cpu().numpy()


# --- placing the symbols in the recording ----------------------------------------------------------

def _descriptors(mel):
    """Cepstra and their slopes, normalised over the utterance so that voice and channel matter less."""
    from scipy.fft import dct

    cepstra = dct(mel, type=2, norm="ortho", axis=1)[:, 1:CEPSTRA + 1]
    slopes = np.gradient(cepstra, axis=0) if len(cepstra) > 1 else np.zeros_like(cepstra)
    both = np.concatenate([cepstra, slopes], axis=1)
    return (both - both.mean(0)) / (both.std(0) + 1e-5)


def warped_boundaries(own, reference, starts):
    """Where the frames ``starts`` of the features ``own`` fall on the warping path to ``reference``; and its mean cost."""
    import librosa

    cost, path = librosa.sequence.dtw(X=own.T, Y=reference.T, metric="euclidean")
    path = path[::-1]
    # The first reference frame matched with each own frame.
    first = np.full(len(own), len(reference))
    np.minimum.at(first, path[:, 0], path[:, 1])
    return first[np.asarray(starts)], float(cost[-1, -1] / len(path))


def _longest_run(flags):
    """(first, stop) of the longest run of true values, or None."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], np.asarray(flags, dtype=np.int8), [0]])))
    if not len(edges):
        return None
    runs = edges.reshape(-1, 2)
    first, stop = runs[np.argmax(runs[:, 1] - runs[:, 0])]
    return int(first), int(stop)


def counts_from_onsets(ids, onsets, silent, min_pause_frames=MIN_PAUSE_FRAMES):
    """Frames owned by each symbol, from the first frame of every sounding symbol and the silent frames.

    Silence between two words goes to the symbol between them, silence at the ends to the first
    and the last symbol. Every sound keeps at least one frame.
    """
    silent = np.asarray(silent, dtype=bool)
    frames = len(silent)
    sounds = [position for position, n in enumerate(ids) if n in SOUNDING_IDS]
    count = len(sounds)
    if len(onsets) != count or not count:
        raise ValueError("one onset is needed for every sound")
    if frames < count:
        raise ValueError(f"the reference has {frames} frames for {count} sounds: it is too short for this text")
    # Increasing, with a frame for every sound before and after.
    begin = np.asarray(onsets, dtype=np.int64).copy()
    for k in range(count):
        begin[k] = max(begin[k], begin[k - 1] + 1 if k else 0)
    for k in range(count - 1, -1, -1):
        begin[k] = min(begin[k], begin[k + 1] - 1 if k + 1 < count else frames - 1)

    counts = np.zeros(len(ids), dtype=np.int64)
    stop = np.append(begin[1:], frames)         # one past the last frame of every sound
    if sounds[0] > 0:
        # The silence before the speech may have been given to the first sound by the warping.
        leading = 0
        while leading < stop[0] - 1 and silent[leading]:
            leading += 1
        begin[0] = leading
        counts[0] = begin[0]
    else:
        begin[0] = 0
    for k in range(count - 1):
        if sounds[k + 1] == sounds[k] + 1:
            continue
        # The warping stretches one of the neighbours over a pause, so both are searched.
        first, last = begin[k] + 1, stop[k + 1] - 1
        run = _longest_run(silent[first:last])
        if run is None or run[1] - run[0] < min_pause_frames:
            continue
        stop[k], begin[k + 1] = first + run[0], first + run[1]
        counts[_pause_owner(ids, sounds[k] + 1, sounds[k + 1])] = run[1] - run[0]
    if sounds[-1] < len(ids) - 1:
        end = frames
        while end > begin[-1] + 1 and silent[end - 1]:
            end -= 1
        counts[-1] += frames - end
        stop[-1] = end
    counts[sounds] = stop - begin
    if counts.sum() != frames or np.any(counts[sounds] < 1):
        raise RuntimeError("the frames of the symbols do not cover the recording")
    return counts.tolist()


def scale_counts(ids, counts, frames, edge=EDGE_FRAMES):
    """The frame counts of a phrase stretched so that it lasts ``frames``, between two edges of silence."""
    sounds = [k for k, n in enumerate(ids) if n in SOUNDING_IDS]
    first, stop = sounds[0], sounds[-1] + 1
    if frames < len(sounds):
        raise ValueError(f"a phrase of {len(sounds)} sounds has only {frames} frames in the reference: "
                         f"it is too short for this text")
    inner = np.asarray(counts[first:stop], dtype=np.float64)
    ends = np.rint(np.cumsum(inner) * frames / inner.sum()).astype(np.int64)
    sounding = np.array([n in SOUNDING_IDS for n in ids[first:stop]])
    # Every sound keeps a frame: forwards from the start, then backwards from the end.
    before = 0
    for k in range(len(ends)):
        before = ends[k] = max(ends[k], before + int(sounding[k]))
    ends[-1] = frames
    for k in range(len(ends) - 2, -1, -1):
        ends[k] = min(ends[k], ends[k + 1] - int(sounding[k + 1]))
    result = np.zeros(len(ids), dtype=np.int64)
    result[first:stop] = np.diff(ends, prepend=0)
    result[0] += edge if first > 0 else 0
    result[-1] += edge if stop < len(ids) else 0
    return result.tolist()


def _runs(flags):
    """[n, 2] first and stop of every run of true values."""
    return np.flatnonzero(np.diff(np.concatenate([[0], np.asarray(flags, dtype=np.int8), [0]]))).reshape(-1, 2)


def silence_noises(silent, voiced):
    """The silent flags with the clicks and breaths that stand alone in pauses made silent too.

    ``voiced(first, stop)`` gives the reliable voiced flags of a stretch of frames.
    """
    result, islands = np.array(silent, dtype=bool), []
    for first, stop in _runs(~result):
        if islands and first - islands[-1][1] < NOISE_GAP_FRAMES:
            islands[-1][1] = stop
        else:
            islands.append([first, stop])
    speech_stop = None
    for first, stop in islands:
        ends_word = speech_stop is not None and first - speech_stop < WORD_END_FRAMES
        if stop - first <= NOISE_FRAMES and not ends_word:
            runs = _runs(voiced(first, stop))
            if not len(runs) or (runs[:, 1] - runs[:, 0]).max() < VOICED_RUN_FRAMES:
                result[first:stop] = True
                continue
        speech_stop = stop
    return result


def predicted_counts(model, phonemes, voice):
    """The frames the model itself would give every symbol; there may be more than the limit of an utterance."""
    with torch.no_grad():
        ids, stress, speaker = _tensors(model, phonemes, voice)
        h = model.text_stage(ids, stress, speaker, None, 1.0)
        return frame_counts(model.timing_stage(h), model.sounding[ids], 1.0)[0].tolist()


def _speech_cost(own, reference):
    import librosa

    return librosa.sequence.dtw(X=own.T, Y=reference.T, metric="euclidean", backtrack=False)


def place_pauses(own, starts, words, chunks):
    """The word (an index into ``words``) that begins every chunk of the recording's speech.

    ``own`` are the features of the model's speech without pauses, ``starts`` the first frame of every sound
    in them, ``words`` the sounds that begin a word. The division with the cheapest warping of all chunks
    is found; a chunk may also share its words with the one before it (then it begins none: None).
    """
    count, bounds = len(chunks), np.append(np.asarray(starts)[words], len(own))
    if count == 1:
        return [0]
    # A first guess from the warping of everything; the choices for a pause are the boundaries around it.
    everything = np.concatenate(chunks)
    found, _ = warped_boundaries(own, everything, bounds[:-1])
    choices = [[0]]
    for cut in np.cumsum([len(chunk) for chunk in chunks])[:-1]:
        near = np.argsort(np.abs(found - cut), kind="stable")[:CUT_CHOICES]
        choices.append(sorted(int(k) for k in near if k > 0))
    choices.append([len(words)])
    best, origin = {(0, 0): 0.0}, {}
    for c in range(count):
        for first in choices[c]:
            if (c, first) not in best:
                continue
            for length in (1, 2):               # one chunk, or two with a pause inside a word
                if c + length > count:
                    break
                stops = [k for k in choices[c + length] if k > first]
                if not stops:
                    continue
                speech = chunks[c] if length == 1 else np.concatenate(chunks[c:c + 2])
                cost = _speech_cost(own[bounds[first]:bounds[stops[-1]]], speech)[:, -1]
                for stop in stops:
                    total = best[c, first] + float(cost[bounds[stop] - bounds[first] - 1]) + (length - 1) * MISSED_PAUSE_COST
                    if total < best.get((c + length, stop), np.inf):
                        best[c + length, stop], origin[c + length, stop] = total, (c, first)
    if (count, len(words)) not in best:
        return [0] + [None] * (count - 1)
    result, at = [None] * count, (count, len(words))
    while at != (0, 0):
        at = origin[at]
        result[at[0]] = at[1]
    return result


def align_reference(model, phonemes, features, passes=ALIGN_PASSES, seed=0):
    """(frames of every symbol, cost of the warping) for the recording ``features``, as ``features.analyse`` gives it.

    The cost is relative: 1 is that of the same speech reversed in time, which fits no better than any other.
    """
    config, (wave, mel, measured), ids = model.config, features, phonemes.ids
    levels = frame_levels(wave, len(mel), config.frame_shift_samples)
    reliable = clean_pitch(measured[:, 0], measured[:, 1])[1] > 0.5
    silent = silence_noises(levels < silence_threshold(levels), lambda first, stop: reliable[first:stop])
    sounds = [position for position, n in enumerate(ids) if n in SOUNDING_IDS]
    words = [k for k, position in enumerate(sounds) if not k or position > sounds[k - 1] + 1]

    # Chunks of speech between clear pauses; no more of them than words.
    pauses = [run for run in _runs(silent) if run[1] - run[0] >= CLEAR_PAUSE_FRAMES]
    inner = sorted((run for run in pauses if run[0] > 0 and run[1] < len(silent)), key=lambda run: run[0] - run[1])
    inner = sorted((int(a), int(b)) for a, b in inner[:len(words) - 1])
    heard = np.flatnonzero(~silent)
    if len(heard) < len(sounds):
        raise ValueError(f"the reference has {len(heard)} frames for {len(sounds)} sounds: it is too short for this text")
    edges = [int(heard[0])] + [k for run in inner for k in run] + [int(heard[-1]) + 1]
    places = list(zip(edges[::2], edges[1::2]))
    speech = [first + np.flatnonzero(~silent[first:stop]) for first, stop in places]
    target = _descriptors(mel[np.concatenate(speech)])
    chunks = np.split(target, np.cumsum([len(chunk) for chunk in speech])[:-1])

    def attempt(voice, counts, prosody=None):
        own, spoken, _ = render(model, phonemes, voice, counts, prosody, seed)
        sounding = np.repeat([n in SOUNDING_IDS for n in ids], spoken)
        own = _descriptors(analyse_mel(own, config)[sounding])
        lengths = np.asarray(spoken)[sounds]
        starts = np.cumsum(lengths) - lengths
        begins = place_pauses(own, starts, words, chunks)
        result, total = np.zeros(len(ids), dtype=np.int64), 0.0
        taken = [c for c, word in enumerate(begins) if word is not None] + [len(chunks)]
        for c, after in zip(taken, taken[1:]):
            first = words[begins[c]]
            stop = words[begins[after]] if after < len(chunks) else len(sounds)
            matched = np.concatenate(speech[c:after])
            begin, end = starts[first], starts[stop] if stop < len(sounds) else len(own)
            onsets, cost = warped_boundaries(own[begin:end], np.concatenate(chunks[c:after]), starts[first:stop] - begin)
            total += cost * len(matched)
            place = slice(places[c][0], places[after - 1][1])
            span = slice(sounds[first], sounds[stop - 1] + 1)
            result[span] = counts_from_onsets(ids[span], matched[np.minimum(onsets, len(matched) - 1)] - place.start,
                                              silent[place])
            if after < len(chunks):
                result[_pause_owner(ids, span.stop, sounds[stop])] += places[after][0] - place.stop
        result[sounds[0] if sounds[0] == 0 else 0] += places[0][0]
        result[-1] += len(silent) - places[-1][1]
        reversed_cost = _speech_cost(own[::-1], target)[-1, -1] / _speech_cost(own, target)[-1, -1]
        return total / len(target), result.tolist(), 1.0 / float(reversed_cost)

    def template(voice):
        edge = min(EDGE_FRAMES, (config.frame_limit - len(target)) // 2)
        return attempt(voice, scale_counts(ids, predicted_counts(model, phonemes, voice), len(target), edge))

    # The voice closest to the recording is the template; later passes start from the frames already found.
    tries = [(*template(voice), voice) for voice in config.voice_names]
    cost, counts, relative, voice = min(tries, key=lambda item: item[0])
    for _ in range(passes - 1):
        new_cost, new_counts, new_relative = attempt(
            voice, counts, lambda own: borrowed_prosody(own, measured, counts, ids))
        if new_cost >= cost:
            break
        cost, counts, relative = new_cost, new_counts, new_relative
    return counts, relative


def analyse_mel(wave, config):
    """The log-mel part of ``features.analyse`` (without its slow pitch tracking)."""
    import librosa

    from .features import LOG_FLOOR

    frames = len(wave) // config.frame_shift_samples
    spectrum = np.abs(librosa.stft(wave, n_fft=config.analysis_fft_size, hop_length=config.frame_shift_samples,
                                   center=True, pad_mode="constant")) ** 2
    weights = librosa.filters.mel(sr=config.sampling_rate_hz, n_fft=config.analysis_fft_size,
                                  n_mels=config.analysis_mel_bands)
    return np.log(np.maximum(weights @ spectrum, np.float32(LOG_FLOOR))).T[:frames]


# --- the prosody ------------------------------------------------------------------------------------------

def borrowed_prosody(own, measured, counts, ids, energy_offset=-4.0, energy_divisor=2.0, pitch_shift=0.0,
                     pitch_range=1.0, loudness=1.0):
    """The recording's melody and loudness in the register of the target voice, [T, 3].

    Pitch moves in semitones around the mean the model itself would give this voice; loudness
    around its mean level. ``loudness`` 0 keeps the model's own loudness. Pauses and the voiced
    flag stay the model's: they follow from the symbols, and the recording may have noise there.
    """
    curve, reliable = clean_pitch(measured[:, 0], measured[:, 1])
    reliable = reliable > 0.5
    if reliable.sum() < MIN_VOICED_FRAMES:
        raise ValueError("no voice with a measurable pitch was found in the reference")
    curve, reliable = torch.from_numpy(curve).to(own), torch.from_numpy(reliable).to(own.device)
    sounding = torch.tensor([n in SOUNDING_IDS for n in ids], device=own.device)
    speech = sounding.repeat_interleave(torch.as_tensor(counts, device=own.device))
    voiced = own[:, 1] > 0
    centre = own[voiced, 0].mean() if bool(voiced.any()) else own[:, 0].mean()
    pitch = centre + pitch_shift + (curve - curve[reliable].mean()) * pitch_range

    level = (torch.from_numpy(measured[:, 2]).to(own) - energy_offset) / energy_divisor
    level = own[speech, 2].mean() + level - level[speech].mean()
    energy = torch.where(speech, own[:, 2] + (level - own[:, 2]) * loudness, own[:, 2])
    return torch.stack((pitch, own[:, 1], energy.clamp(*ENERGY_BOUNDS)), dim=1)


def dub(model, phonemes, voice, reference, vocoder=None, pitch_shift=0.0, pitch_range=1.0, loudness=1.0, counts=None,
        seed=0):
    """Speak ``phonemes`` with the timing, melody and loudness of ``reference`` (mono samples at the model's rate).

    ``counts`` gives the frames of every symbol when they are known; otherwise they are found.
    ``pitch_shift`` is in natural-log units (0.0578 per semitone).
    """
    config = model.config
    _require_source_filter(model)
    _voice_id(model, voice)
    if vocoder is not None and (vocoder.config.source_filter or vocoder.config.sampling_rate_hz != config.sampling_rate_hz):
        raise ValueError("the vocoder must be a neural checkpoint of the same sampling rate")
    if len(phonemes) > config.symbol_limit:
        raise ValueError(f"{len(phonemes)} symbols in one utterance, the limit is {config.symbol_limit}")
    if not PITCH_RANGE_RANGE[0] <= pitch_range <= PITCH_RANGE_RANGE[1] or not np.isfinite(pitch_shift):
        raise ValueError(f"the pitch range must lie in {PITCH_RANGE_RANGE} and the pitch shift be finite")
    if not 0.0 <= loudness <= 1.0:
        raise ValueError("loudness must lie between 0 and 1")
    reference = np.asarray(reference, dtype=np.float32)
    if reference.ndim != 1 or not np.isfinite(reference).all():
        raise ValueError("the reference must be one channel of finite samples")
    frames = -(-len(reference) // config.frame_shift_samples)
    if frames > config.frame_limit:
        raise TooManyFrames(f"the reference has {frames} frames, the limit of one utterance is {config.frame_limit} "
                            f"({config.frame_limit * config.frame_shift_samples / config.sampling_rate_hz:.0f} s): "
                            f"take a shorter stretch")
    if frames < 2:
        raise ValueError("the reference is empty")

    features = analyse(reference, config)
    measured, cost = features[2], None
    if counts is None:
        if (clean_pitch(measured[:, 0], measured[:, 1])[1] > 0.5).sum() < MIN_VOICED_FRAMES:
            raise ValueError("no voice with a measurable pitch was found in the reference")
        counts, cost = align_reference(model, phonemes, features, seed=seed)
    elif len(counts) != len(phonemes) or sum(counts) != frames:
        raise ValueError("the given frame counts do not fit the text and the reference")

    def borrow(own):
        return borrowed_prosody(own, measured, counts, phonemes.ids, config.energy_offset, config.energy_divisor,
                                pitch_shift, pitch_range, loudness)

    samples, counts, prosody = render(model, phonemes, voice, counts, borrow, seed)
    if vocoder is not None:
        samples = revoice(vocoder, samples)
    if not np.isfinite(samples).all():
        raise RuntimeError("the model produced samples that are not finite")
    return Dub(samples[:len(reference)], counts, prosody.cpu().numpy(), cost)
