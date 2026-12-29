"""Emotion stages: the split of the uploaded recordings and the training command on Modal."""

import json
import sys
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from liltts.text import frontend_fingerprint, phonemize_with_focus  # noqa: E402
from liltts.trainer import branch  # noqa: E402
from test_focus_training import FOCUS, TEXT, Run, checkpoint_of, pipeline, value_of  # noqa: E402,F401
from upload_emotional_speech import VOICES, build  # noqa: E402

BASE = json.loads((ROOT / "config_be_focus.json").read_text(encoding="utf-8"))


def branch_without_data(run, checkpoint, donors=None):
    data = types.SimpleNamespace(train=types.SimpleNamespace(annotation_fingerprint="a"))
    branch(run, data, {**checkpoint, "frontend": frontend_fingerprint(), "annotation": "a"}, False, donors)


def rows():
    return [{"id": f"{tag}_{n:04d}", "voice": voice, "tag": tag, "text": f"{tag} {n}"}
            for voice in VOICES + ("Kore",) for tag in ("neutral", "angry", "whispers") for n in range(20)]


def test_both_voices_hold_out_the_same_lines_and_other_voices_are_left_out():
    splits, styles, config = build(rows(), VOICES, BASE)
    assert {name: len(part) for name, part in splits.items()} == {"train": 72, "validation": 24, "test": 24}
    for part in splits.values():
        lines = {voice: {r["id"].split("@")[0] for r in part if r["voice_id"] == voice} for voice in VOICES}
        assert lines[VOICES[0]] == lines[VOICES[1]] and {r["voice_id"] for r in part} == set(VOICES)
    assert set(styles.values()) == {"angry", "whispers"} and not any(name.startswith("neutral") for name in styles)
    assert config["voice_names"] == ["MALE1", "FEMALE1", *VOICES] and config["style_names"] == ["angry", "whispers"]
    assert config["voiceless_style_names"] == ["whispers"] and config["style_film"] is True
    assert all(config[key] == value for key, value in BASE.items() if key != "voice_names")
    with pytest.raises(ValueError, match="two splits"):
        build([{**r, "text": "same"} for r in rows()], VOICES, BASE)


def test_the_emotion_run_branches_from_the_focus_run_and_is_resumed(pipeline):
    data = pipeline.VOL_WORK / "emotion/data"
    data.mkdir(parents=True)
    (data / "strengths.json").write_text("{}")
    (pipeline.VOL_WORK / "runs/acoustic-focus").mkdir()
    (pipeline.VOL_WORK / "runs/acoustic-focus/last.pt").write_bytes(b"focus")
    pipeline.emotion_acoustic(steps=135000)
    train, listen = pipeline.commands
    assert Path(value_of(train, "--start-from")).read_bytes() == b"focus" and "--other-data" in train
    assert value_of(train, "--new-voices-from") == "FEMALE1,MALE1" and "--oversample" not in train
    assert {"--styles", "--strengths", "--focus"} <= set(train) and "emotion_samples.py" in listen[2]
    (pipeline.VOL_WORK / "runs/acoustic-emotion").mkdir(exist_ok=True)
    (pipeline.VOL_WORK / "runs/acoustic-emotion/last.pt").write_bytes(b"half way")
    pipeline.emotion_acoustic(steps=135000)
    assert Path(value_of(pipeline.commands[2], "--resume")).read_bytes() == b"half way"
    assert "--start-from" not in pipeline.commands[2]
    assert (pipeline.VOL_WORK / "runs/acoustic-focus/last.pt").read_bytes() == b"focus"


def test_a_part_of_the_old_voices_is_mixed_in(pipeline, monkeypatch):
    monkeypatch.setattr(pipeline, "REMOTE_CONFIG_PATH", ROOT / "config_be.json")
    monkeypatch.setattr(pipeline, "EMOTION_OLD_HOURS", 0.05)        # 16,875 frames
    monkeypatch.setattr(pipeline, "EMOTION_OLD_HELD_OUT", 2)
    monkeypatch.setattr(pipeline, "_save_features_tar", lambda source, target: None)

    def write(folder, name, voices, count):
        folder.mkdir(parents=True)
        for split in ("train", "validation", "test"):
            (folder / f"{split}.jsonl").write_text("".join(json.dumps(
                {"id": f"{voice}_{split}_{n}", "speaker": voice, "text_hash": f"{name}{voice}{split}{n}", "frames": 1000,
                 "path": f"{split}/{voice}{n}.pt", "annotation": name}) + "\n" for voice in voices for n in range(count)))
        (folder / "annotations.json").write_text(json.dumps({"fingerprint": name, "identity": name, "complete": True}))

    data = pipeline.LOCAL_WORK / "data"
    write(data / "annotations", "new", VOICES, 3)
    write(pipeline.VOL_WORK / "annotations", "old", ("MALE1", "FEMALE1"), 40)
    (data / "focus.json").write_text(json.dumps({f"{VOICES[0]}_train_0": [[1, 2]]}))
    pipeline._keep_focus_labels("acoustic-focus", json.dumps(
        {f"MALE1_{split}_{n}": [[1, 3]] for split in ("train", "validation") for n in range(40)}).encode())
    pipeline._mix_in_old_voices(data)

    def read(split):
        return [json.loads(line) for line in (data / f"annotations/{split}.jsonl").read_text().splitlines()]

    train, held_out = read("train"), read("validation")
    assert [sum(r["speaker"] == v for r in train) for v in (*VOICES, "MALE1", "FEMALE1")] == [3, 3, 17, 17]
    assert [sum(r["speaker"] == v for r in held_out) for v in ("MALE1", "FEMALE1")] == [2, 2] and len(read("test")) == 6
    fingerprint = json.loads((data / "annotations/annotations.json").read_text())["fingerprint"]
    assert {r["annotation"] for r in train + held_out} == {fingerprint} and fingerprint not in ("new", "old")
    assert len(json.loads((data / "focus.json").read_text())) == 1 + 17 + 2
    assert len((pipeline.LOCAL_WORK / "old/names.txt").read_text().splitlines()) == 38


def test_a_finished_model_gains_voices_tags_and_style_layers_and_speaks_as_before():
    torch.manual_seed(1)
    old = Run(**FOCUS)
    grown = dict(voice_names=("MALE1", "FEMALE1", *VOICES), style_names=("angry", "whispers"),
                 voiceless_style_names=("whispers",), style_film=True)
    new = Run(**FOCUS, **grown)
    branch_without_data(new, checkpoint_of(old), "FEMALE1,MALE1")
    loaded = new.recipe["started_from"]["loaded"]
    assert sum("style_film" in name for name in loaded["new"]) == 2
    phonemes, _ = phonemize_with_focus(TEXT)
    ids, stress = torch.tensor([phonemes.ids]), torch.tensor([phonemes.stress])

    def spoken(run, voice, **more):
        return run.side.model.eval()(ids, stress, torch.tensor([len(phonemes)]), torch.tensor([voice]), seed=3, **more)[0]

    assert torch.equal(spoken(new, 0), spoken(old, 0)) and torch.equal(spoken(new, 1), spoken(old, 1))
    assert torch.equal(spoken(new, 2), spoken(old, 1)) and torch.equal(spoken(new, 3), spoken(old, 0))
    model = new.side.model                 # once a tag has a vector, its style layers change the speech
    with torch.no_grad():
        model.frame_stage.style_table.weight[1:].normal_(0, 0.5)
    before = spoken(new, 2, style=torch.tensor([1]))
    with torch.no_grad():
        model.prosody_stage.style_film.weight.normal_(0, 0.5)
    after = spoken(new, 2, style=torch.tensor([1]))
    assert before.shape != after.shape or not torch.equal(before, after)
    with pytest.raises(ValueError, match="may only add"):
        branch_without_data(Run(**FOCUS, **{**grown, "style_film": False}), checkpoint_of(new))


def test_the_trial_measures_the_real_command_and_keeps_nothing(pipeline, monkeypatch):
    data = pipeline.VOL_WORK / "emotion/data"
    data.mkdir(parents=True)
    (data / "strengths.json").write_text("{}")
    (pipeline.VOL_WORK / "runs/acoustic-focus").mkdir()
    (pipeline.VOL_WORK / "runs/acoustic-focus/last.pt").write_bytes(b"focus")
    before = sorted(pipeline.VOL_WORK.rglob("*"))
    monkeypatch.setattr(pipeline, "_watch_gpu", lambda stop, samples, metrics: samples.extend(
        [(1, 10.0, 20480.0), (2, 80.0, 1.0), (3, 90.0, 1.0), (4, 0.0, 1.0)]))

    def run(command, **_):
        pipeline.commands.append(command)
        if "--output" in command:
            (Path(value_of(command, "--output")) / "metrics.jsonl").write_text("".join(
                json.dumps({"step": 105000 + step, "steps_per_second": speed, "validation_timing": 0.1}) + "\n"
                for step, speed in ((50, 1.0), (100, 1.0), (150, 4.0), (200, 5.0), (250, 6.0))))

    monkeypatch.setattr(pipeline.subprocess, "run", run)
    result = pipeline._emotion_trial("H100", 250, 30000)
    assert result["steps_per_second"] == 5.0 and result["gpu_memory_peak_gib"] == 20.0
    assert result["gpu_utilisation_percent"] == 85.0
    assert result["dollars"] == round(30000 / 5 / 3600 * (4.29 + 8 * 0.0473 + 32 * 0.008), 2)
    assert "--lazy-read" not in pipeline.commands[0] and value_of(pipeline.commands[0], "--steps") == "105250"
    assert sorted(pipeline.VOL_WORK.rglob("*")) == before


def test_prefetched_batches_and_the_sampler_state_are_those_of_a_plain_run():
    from liltts.batching import LengthGroupedSampler, Prefetcher, TrainingData, assemble

    class Rows:
        def __getitem__(self, index):
            n = 5 + index
            return {"symbol_ids": torch.full((3,), index), "stress_ids": torch.zeros(3, dtype=torch.long),
                    "frame_counts": torch.ones(3, dtype=torch.long), "mel_frames": torch.full((n, 2), float(index)),
                    "prosody_frames": torch.zeros(n, 3), "pitch_reliable": torch.ones(n), "waveform": torch.zeros(n * 4),
                    "voice_id": 0}

    def fresh():
        return TrainingData(Rows(), None, list(range(40)), LengthGroupedSampler([5 + n for n in range(40)], 200, 8, seed=3), [])

    plain, other = fresh(), fresh()
    ahead = Prefetcher(other, 3, "cpu")
    for _ in range(60):                     # beyond one refill of the sampler
        examples = plain.next_examples()
        batch, frames = ahead.next()
        assert frames == [len(e["mel_frames"]) for e in examples]
        assert all(torch.equal(batch[name], tensor) for name, tensor in assemble(examples).items())
        ours, theirs = ahead.state(), plain.sampler.state()
        assert torch.equal(ours["generator"], theirs["generator"]) and ours["pending"] == theirs["pending"]
    ahead.close()

    class Broken(Rows):
        def __getitem__(self, index):
            raise OSError("no file")

    broken = fresh()
    broken.train = Broken()
    with pytest.raises(OSError, match="no file"):
        Prefetcher(broken, 3, "cpu").next()


def test_the_head_run_uses_the_emotion_data_and_only_parts_that_exist(pipeline):
    data, runs = pipeline.VOL_WORK / "emotion/data", pipeline.VOL_WORK / "runs"
    data.mkdir(parents=True)
    (data / "strengths.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="acoustic-emotion"):
        pipeline.emotion_head(steps=15000)
    for name in ("acoustic-emotion/inference.pt", "head-focus/head.pt", "vocoder-384x8/vocoder-0250000.pt", "flow/flow.pt",
                 "vocoder_gan/vocoder.pt"):
        (runs / name).parent.mkdir(parents=True, exist_ok=True)
        (runs / name).write_bytes(name.encode())
    pipeline.commands.clear()
    pipeline.emotion_head(steps=15000)
    train, attach, listen = pipeline.commands
    assert Path(train[3]).read_bytes() == b"acoustic-emotion/inference.pt" and Path(train[4]) == pipeline.LOCAL_WORK / "data"
    assert Path(value_of(train, "--init")).read_bytes() == b"head-focus/head.pt"
    assert value_of(train, "--head-prosody") == "bent" and value_of(train, "--steps") == "15000"
    assert "--strengths" in train and "--no-warmup" not in train
    assert Path(value_of(attach, "--mu")) == Path(train[5]) / "head.pt" and value_of(attach, "--output") == listen[3]


def test_a_style_has_the_usual_strength_unless_told_otherwise(monkeypatch):
    from liltts import cli, speak
    seen = []

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))

        def forward(self, *args, style_strength, **more):
            seen.append(style_strength)
            return torch.zeros(1, 10), torch.tensor([10]), None

    monkeypatch.setattr(speak, "_voice_id", lambda model, voice: 0)
    monkeypatch.setattr(speak, "_style_tensor", lambda *args: None)
    from liltts.text import phonemize
    speak.synthesize(Model(), phonemize("Так."), "a", style="angry")
    speak.synthesize(Model(), phonemize("Так."), "a", style="angry", style_strength=1.0)
    assert seen == [1.5, 1.0]
    commands = next(a for a in cli.build_parser()._actions if getattr(a, "choices", None))
    assert commands.choices["speak"].get_default("style_strength") == 1.5


def test_the_flow_and_the_vocoder_are_trained_on_the_emotion_data(pipeline, monkeypatch):
    data, runs = pipeline.VOL_WORK / "emotion/data", pipeline.VOL_WORK / "runs"
    data.mkdir(parents=True)
    (data / "strengths.json").write_text("{}")
    for name in ("acoustic-emotion/inference.pt", "head-emotion/head.pt", "vocoder-emotion/vocoder-0020000.pt",
                 "vocoder-emotion/vocoder-0040000.pt", "vocoder-emotion/last.pt", "flow/flow.pt"):
        (runs / name).parent.mkdir(parents=True, exist_ok=True)
        (runs / name).write_bytes(name.encode())
    pipeline.commands.clear()
    pipeline.emotion_generator(flow_steps=40000, gan_steps=15000)
    flow, gan, attach, listen = pipeline.commands
    assert Path(value_of(flow, "--mu")).read_bytes() == b"head-emotion/head.pt"
    assert Path(value_of(flow, "--init")).read_bytes() == b"flow/flow.pt" and value_of(flow, "--head-prosody") == "bent"
    assert Path(value_of(gan, "--flow")) == Path(flow[5]) / "flow.pt" == Path(value_of(attach, "--flow"))
    assert Path(value_of(gan, "--vocoder-init")).read_bytes() == b"vocoder-emotion/vocoder-0040000.pt"
    assert Path(value_of(gan, "--critics")).read_bytes() == b"vocoder-emotion/last.pt" and value_of(gan, "--mrd") == "0.5"
    assert value_of(gan, "--voice") == "uk-ua-advisor-2" and value_of(gan, "--head-prosody") == "matched"
    assert all("--strengths" in c and "--no-warmup" not in c for c in (flow, gan)) and value_of(attach, "--output") == listen[3]
    # A flow that is ready is taken as it is; an unfinished one is trained again.
    for step, count in ((40000, 3), (35000, 4)):
        (runs / "flow-emotion").mkdir(exist_ok=True)
        torch.save({"step": step}, runs / "flow-emotion/flow.pt")
        pipeline.commands.clear()
        pipeline.emotion_generator(flow_steps=40000, gan_steps=15000)
        assert len(pipeline.commands) == count
    assert Path(value_of(pipeline.commands[-2], "--model")).read_bytes() == b"acoustic-emotion/inference.pt"
    (runs / "acoustic-emotion/inference_tempo.pt").write_bytes(b"tempo")
    # From the vocoder of the released model, into a folder of its own.
    (runs / "vocoder-384x8/vocoder-0250000.pt").write_bytes(b"released")
    pipeline.commands.clear()
    pipeline.emotion_generator(flow_steps=40000, gan_steps=15000, vocoder_run="vocoder-384x8")
    gan = pipeline.commands[-3]
    assert Path(value_of(gan, "--vocoder-init")).read_bytes() == b"released"
    assert Path(gan[5]).name == "vocoder_gan-emotion-from-vocoder-384x8"
    assert Path(value_of(pipeline.commands[-2], "--model")).read_bytes() == b"tempo"


def test_the_vocoder_continues_on_the_emotion_recordings_and_is_resumed(pipeline, monkeypatch):
    data, run = pipeline.VOL_WORK / "emotion/data", pipeline.VOL_WORK / "runs/vocoder-emotion"
    data.mkdir(parents=True)
    (data / "strengths.json").write_text("{}")
    (data / "config.json").write_text(json.dumps({"voice_names": ["MALE1", *VOICES]}))
    packed = []
    monkeypatch.setattr(pipeline, "_pack_vocoder_from_features", lambda *args: packed.append(args))
    pipeline.commands.clear()
    pipeline.emotion_vocoder(steps=40000)
    command = pipeline.commands[0]
    assert Path(value_of(command, "--init")).read_bytes() == b"v" and value_of(command, "--steps") == "40000"
    assert packed[0][3] == ["MALE1", *VOICES] and str(packed[0][2]) == command[3]
    run.mkdir(exist_ok=True)
    (run / "last.pt").write_bytes(b"half way")
    pipeline.emotion_vocoder(steps=40000)
    assert (Path(command[4]) / "last.pt").read_bytes() == b"half way"


def test_the_tempo_loss_wants_the_recorded_lengths():
    import train_tempo

    counts = torch.tensor([[20.0, 8.0, 0.0, 9.0, 30.0, 7.0, 12.0]])
    sounding, mask = torch.tensor([[False, True, False, True, False, True, False]]), torch.ones(1, 7, dtype=torch.bool)
    exact = torch.stack((torch.log1p(counts), torch.where(counts > 0, 9.0, -9.0)), -1)
    hasty = exact - torch.tensor([0.3, 0.0])
    assert train_tempo.tempo_loss(exact, sounding, counts, mask) < 0.01 < train_tempo.tempo_loss(hasty, sounding, counts, mask)
    model = Run(**FOCUS, voice_names=("MALE1", *VOICES), style_names=("angry",), style_film=True).side.model.eval()
    phonemes, _ = phonemize_with_focus(TEXT)
    row = {"id": "a", "speaker": VOICES[0], "tokens": list(phonemes.ids), "stress": list(phonemes.stress), "durations": [5] * len(phonemes)}
    with torch.no_grad():
        plain, tagged = (train_tempo.symbol_states(model, [row, {**row, "tokens": row["tokens"][:9], "stress": row["stress"][:9],
                                                                "durations": [5] * 9}], styles, {}) for styles in ({}, {"a": "angry"}))
    assert [len(example[0]) for example in plain] == [len(phonemes), 9] and tagged[0][0].shape == plain[0][0].shape
