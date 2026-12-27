"""Training rows for the mel head and the flow whose sound really has the pitch the head is given.

A head trained on the model's own predicted pitch (``--head-prosody own``) learns to ignore it: the recording it has to
draw was spoken with another pitch. Raising a word at synthesis then hardly changes the sound. Two other ways to train:

``matched``  the acoustic states and the prosody are those of the recording, so sound and pitch agree.
``bent``     the same, and in part of the rows (``share``) the pitch curve is bent at random. The sound of such a row is
             made by the model's own source-filter stage, which follows a pitch curve exactly. That sound is rougher than
             a recording, so its coarse spectrum is corrected by the difference between the recording and what the
             source-filter stage makes of the unbent row: only the harmonics are taken from the bent sound.

``matched`` alone did not make a trained head follow the pitch, ``bent`` did.
"""
import torch
import torch.nn.functional as F

BEND = 4.0              # standard deviation of the bends, semitones
LARGEST_BEND = 8.0
KNOT_FRAMES = 25        # frames between two random values of a bend, about the length of a word
SMOOTH_BANDS, SMOOTH_FRAMES = 15, 5     # wide enough to hide single harmonics
SEMITONES = 17.312340490667562          # per unit of the pitch channel, 12 / ln 2
MODES = ("recorded", "own", "matched", "bent")


def bend(prosody, generator=None):
    """[B, T, 3] with a smooth random curve added to the pitch of every row."""
    rows, frames = prosody.shape[:2]
    knots = torch.randn(rows, 1, max(2, frames // KNOT_FRAMES), generator=generator).to(prosody.device)
    curve = F.interpolate(knots * BEND, size=frames, mode="linear", align_corners=True)[:, 0]
    out = prosody.clone()
    out[..., 0] += curve.clamp(-LARGEST_BEND, LARGEST_BEND) / SEMITONES
    return out


def recorded_states(model, batch):
    """(acoustic states, frame mask, prosody) on the prosody of the batch."""
    rows = torch.ones(batch["symbol_ids"].shape[0], dtype=torch.bool, device=batch["symbol_ids"].device)
    passed = model.recorded_pass(batch, 1.0, recorded=rows, tests=False)
    return passed.acoustic_states, passed.frame_mask, passed.condition


def _drawn(model, acoustic, prosody, mask, feature):
    """Log-mel of the source-filter sound."""
    totals = mask.sum(1)
    # As long as the padded states: the rows of a batch that are bent may all be shorter than its longest one.
    noise = torch.randn(len(totals), mask.shape[1] * model.config.frame_shift_samples, device=acoustic.device)
    with torch.autocast(acoustic.device.type, enabled=False):
        sound = model.source_filter_stage(acoustic.float(), model.pitch_hz(prosody[..., 0].float()), totals, noise)
        return feature(sound.float())[..., :mask.shape[1]].transpose(1, 2)


def _smooth(x, mask):
    """Mean over neighbouring frames and bands, over real frames only."""
    size, pad = (SMOOTH_FRAMES, SMOOTH_BANDS), (SMOOTH_FRAMES // 2, SMOOTH_BANDS // 2)
    m = mask[:, None, :, None].expand(-1, 1, -1, x.shape[-1]).to(x.dtype)
    mean = lambda y: F.avg_pool2d(y, size, 1, pad, count_include_pad=False)
    return (mean(x[:, None] * m) / mean(m).clamp(min=1e-4))[:, 0]


def rows_of(batch, chosen):
    count = batch["symbol_ids"].shape[0]
    return {name: value[chosen] if torch.is_tensor(value) and value.shape[:1] == (count,) else value
            for name, value in batch.items()}


def bent_rows(model, batch, feature, target, plain, mask, prosody, generator=None):
    """(acoustic states, prosody, target) of the whole batch with bent pitch; ``plain``, ``mask`` and ``prosody`` are
    what ``recorded_states`` gave for it."""
    ours, _, curve = recorded_states(model, {**batch, "prosody_frames": bend(batch["prosody_frames"], generator)})
    coarse = _smooth(target - _drawn(model, plain, prosody, mask, feature), mask)
    return ours, curve, (_drawn(model, ours, curve, mask, feature) + coarse) * mask[..., None]


def training_batch(model, batch, feature, mode="matched", share=0.5, generator=None):
    """(acoustic states, frame mask, prosody, target log-mel [B, T, bands]) for ``matched`` and ``bent``."""
    if not hasattr(model, "source_filter_stage"):
        raise ValueError("bent pitch needs the acoustic model with its source-filter stage, not a finished neural one")
    acoustic, mask, prosody = recorded_states(model, batch)
    with torch.autocast(acoustic.device.type, enabled=False):
        target = feature(batch["waveform"].float())[..., :mask.shape[1]].transpose(1, 2)
    if mode == "bent":
        chosen = torch.nonzero(torch.rand(mask.shape[0], generator=generator) < share)[:, 0].to(mask.device)
        if len(chosen):
            ours, curve, sound = bent_rows(model, rows_of(batch, chosen), feature, target[chosen], acoustic[chosen],
                                           mask[chosen], prosody[chosen], generator)
            width = sound.shape[1]
            acoustic, prosody, target = acoustic.clone(), prosody.clone(), target.clone()
            acoustic[chosen, :width], prosody[chosen, :width] = ours.to(acoustic.dtype), curve.to(prosody.dtype)
            target[chosen, :width] = sound.to(target.dtype)
    return acoustic, mask, prosody, target


def pitch_following(model, head, batches, feature, seed=0):
    """How much of the change that a bent pitch makes in the spectrogram the head makes too: 1 all of it, 0 none."""
    generator, both, own = torch.Generator().manual_seed(seed), 0.0, 0.0
    with torch.no_grad():
        for batch in batches:
            acoustic, mask, prosody = recorded_states(model, batch)
            target = feature(batch["waveform"].float())[..., :mask.shape[1]].transpose(1, 2)
            ours, curve, _ = bent_rows(model, batch, feature, target, acoustic, mask, prosody, generator)
            wanted = _drawn(model, ours, curve, mask, feature) - _drawn(model, acoustic, prosody, mask, feature)
            made = head(ours, curve, mask).float() - head(acoustic, prosody, mask).float()
            voiced = (mask & (batch["prosody_frames"][:, :mask.shape[1], 1] > 0.5))[..., None]
            both += float((wanted * made * voiced).sum())
            own += float((wanted ** 2 * voiced).sum())
    return round(both / max(own, 1e-9), 3)
