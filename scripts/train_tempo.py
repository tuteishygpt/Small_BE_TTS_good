"""Train the timing stage of a finished model again, so that the emotions get the tempo and the pauses of the recordings.

The stage learns from the symbol states and the aligned lengths alone: no audio, no GPU, some minutes on a processor.
The usual loss (log-length of every symbol) pulls all tags towards one tempo; here the length of the whole utterance
and of its pauses counts as well. Every other weight stays as it is, so the head, the flow and the vocoder still fit.

    python scripts/train_tempo.py checkpoints/emotion/inference.pt data/emotion/data checkpoints/emotion/inference_tempo.pt

DATA holds annotations/train.jsonl, styles.json and strengths.json.
"""
import argparse, json, math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from liltts.checkpoint import load_checkpoint
from liltts.network import choose_focus_words


def symbol_states(model, rows, styles, strengths, size=64):
    """Per row the input of the timing stage as in synthesis, which symbols sound, and the recorded frames."""
    names, voices = model.config.style_names, model.config.voice_names
    result, order = [None] * len(rows), sorted(range(len(rows)), key=lambda i: len(rows[i]["tokens"]))
    for start in range(0, len(order), size):
        chosen = order[start:start + size]
        lengths = torch.tensor([len(rows[i]["tokens"]) for i in chosen])
        longest = int(lengths.max())
        ids, stress = (torch.tensor([rows[i][key] + [0] * (longest - len(rows[i][key])) for i in chosen])
                       for key in ("tokens", "stress"))
        mask = torch.arange(longest)[None] < lengths[:, None]
        style = torch.tensor([names.index(styles[rows[i]["id"]]) + 1 if rows[i]["id"] in styles else 0 for i in chosen])
        strength = torch.tensor([float(strengths.get(rows[i]["id"], 1.0)) for i in chosen]).view(-1, 1, 1)
        h = model.text_stage(ids, stress, torch.tensor([voices.index(rows[i]["speaker"]) for i in chosen]), style, strength, mask)
        sounding = model.sounding[ids] & mask
        if model.has_focus:
            h = model.focus_stage(h, choose_focus_words(model.focus_stage.scores(h), sounding, model.closing[ids], lengths), mask)
        for row, i in enumerate(chosen):
            n = int(lengths[row])
            result[i] = h[row, :n].half(), sounding[row, :n], torch.tensor(rows[i]["durations"], dtype=torch.float32)
    return result


def tempo_loss(timing, sounding, counts, mask):
    present, pause = (counts > 0) & mask, mask & ~sounding
    inner = pause.clone()
    inner[:, 0] = False                             # the silence before the speech is not a pause
    mean = lambda value, where: (value * where).sum() / where.sum().clamp(min=1)
    frames = torch.expm1(timing[..., 0].clamp(0, 6))
    speech = torch.log((frames * sounding).sum(1)) - torch.log((counts * sounding).sum(1))
    silence = (frames * torch.sigmoid(timing[..., 1]) * inner).sum(1) / 40, (counts * inner).sum(1) / 40
    return (mean((timing[..., 0] - torch.log1p(counts)) ** 2, present.float())
            + mean(F.binary_cross_entropy_with_logits(timing[..., 1], (counts > 0).float(), reduction="none"), pause.float())
            + 8 * (speech ** 2).mean() + 0.5 * F.smooth_l1_loss(*silence))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path); parser.add_argument("data", type=Path); parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=1500); parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--lr", type=float, default=5e-4); parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    model = load_checkpoint(args.checkpoint, "cpu")
    side = [json.loads((args.data / name).read_text(encoding="utf-8")) for name in ("styles.json", "strengths.json")]
    rows = [json.loads(line) for line in (args.data / "annotations/train.jsonl").read_text(encoding="utf-8").split("\n") if line.strip()]
    with torch.no_grad():
        examples = symbol_states(model, rows, *side)
    examples.sort(key=lambda example: len(example[0]))
    stage, random = model.timing_stage.requires_grad_(True).train(), np.random.default_rng(args.seed)
    optimizer = torch.optim.AdamW(stage.parameters(), args.lr, weight_decay=1e-2)
    for step in range(args.steps):
        for group in optimizer.param_groups:
            group["lr"] = args.lr * 0.5 * (1 + math.cos(math.pi * step / args.steps))
        start = int(random.integers(0, max(1, len(examples) - args.batch + 1)))
        h, sounding, counts = (torch.nn.utils.rnn.pad_sequence(part, batch_first=True) for part in zip(*examples[start:start + args.batch]))
        lengths = torch.tensor([len(example[0]) for example in examples[start:start + args.batch]])
        mask = torch.arange(h.shape[1])[None] < lengths[:, None]
        loss = tempo_loss(stage(h.float(), mask), sounding, counts, mask)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(stage.parameters(), 1.0)
        optimizer.step()
        if (step + 1) % 250 == 0 or step + 1 == args.steps:
            print(json.dumps({"step": step + 1, "loss": round(float(loss), 4)}), flush=True)
    stored = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    for name, value in stage.state_dict().items():
        key = f"timing_stage.{name}"
        stored["model"][key] = value.detach().to(stored["model"][key].dtype).clone()
    torch.save(stored, args.output)
    print(f"-> {args.output}", flush=True)


if __name__ == "__main__":
    main()
