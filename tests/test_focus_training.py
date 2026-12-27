"""Logical stress added to a finished Belarusian model: the branch, synthesis, the ONNX inputs, the Modal stages."""

import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from liltts.config import NEURAL, Config, data_config
from liltts.export import SingleUtterance, export_onnx, input_names
from liltts.network import Network
from liltts.objective import ModelSide
from liltts.speak import speak, split_sentences
from liltts.text import frontend_fingerprint, phonemize_with_focus
from liltts.trainer import ADDED_FREELY, branch

ROOT = Path(__file__).resolve().parents[1]
FOCUS = dict(has_focus_word=True, prosody_focus=True)
SMALL = dict(voice_names=("MALE1", "FEMALE1"), model_width=16, attention_heads=2, block_inner_width=32, text_blocks=1,
             prosody_blocks=1, acoustic_blocks=1, timing_width=12, text_loops=2, prosody_loops=2, acoustic_voices=True)
WAVES = dict(waveform_method=NEURAL, mel_stage_width=16, mel_stage_blocks=1, wave_stage_width=16, wave_stage_blocks=1)
TEXT = "Я *ўчора* купіла новую машыну."


def focus_model():
    torch.manual_seed(0)
    model = Network(Config(**SMALL, **WAVES, **FOCUS)).eval()
    with torch.no_grad():
        model.timing_stage.readout.bias.copy_(torch.tensor([1.5, 0.0]))
        for table in (model.focus_stage.mark_table, model.frame_stage.focus_table, model.prosody_stage.focus_delta):
            table.weight[1:].normal_(0, 0.5)
    return model


# --- the branch ------------------------------------------------------------------------------------------------

def test_the_focus_configuration_only_adds_the_focus_word():
    plain, focus = (data_config(ROOT / name).to_dict() for name in ("config_be.json", "config_be_focus.json"))
    assert {key for key in focus if focus[key] != plain.get(key)} == set(FOCUS) <= set(ADDED_FREELY)
    assert focus == {**plain, **FOCUS}


class Run:
    """What ``branch`` needs of a trainer."""

    def __init__(self, **changes):
        self.config = Config(**{**SMALL, **changes})
        self.side, self.recipe, self.step = ModelSide(self.config), {}, 0


def checkpoint_of(run, step=85):
    return {"config": run.config.to_dict(), "model_side_tensors": {n: t.detach().clone() for n, t in run.side.ordered()},
            "step": step, "recipe": {"adversarial_from": 1000}, "datasets": []}


def test_a_finished_model_gains_the_focus_stage_and_speaks_as_before():
    torch.manual_seed(1)
    old = Run()
    new = Run(**FOCUS)
    branch_without_data(new, checkpoint_of(old))
    assert new.step == 85 and not new.recipe["started_from"]["loaded"]["grown"]
    assert all("focus" in name for name in new.recipe["started_from"]["loaded"]["new"])
    before, after = dict(old.side.ordered()), dict(new.side.ordered())
    assert all(torch.equal(tensor, after[name]) for name, tensor in before.items())
    phonemes, focus = phonemize_with_focus(TEXT)
    ids, stress = torch.tensor([phonemes.ids]), torch.tensor([phonemes.stress])
    row = ids, stress, torch.tensor([len(phonemes)]), torch.tensor([1])
    plain = old.side.model.eval()(*row, seed=3)[0]
    assert torch.equal(new.side.model.eval()(*row, focus=torch.tensor([focus]), focus_strength=0.0, seed=3)[0], plain)


def branch_without_data(run, checkpoint):
    data = types.SimpleNamespace(train=types.SimpleNamespace(annotation_fingerprint="a"))
    branch(run, data, {**checkpoint, "frontend": frontend_fingerprint(), "annotation": "a"})


@pytest.mark.parametrize("lost", [dict(), dict(has_focus_word=True)])
def test_a_branch_never_drops_the_focus_stage(lost):
    with pytest.raises(ValueError, match="may only add"):
        branch_without_data(Run(**lost), checkpoint_of(Run(**FOCUS)))


# --- synthesis -------------------------------------------------------------------------------------------------

def test_a_sentence_may_begin_or_end_with_a_starred_word():
    assert split_sentences("Гэта так. *Ён* прыйшоў *сам.* Мы рады!") == ["Гэта так.", "*Ён* прыйшоў *сам.*", "Мы рады!"]
    assert split_sentences("Гэта так. Ён прыйшоў.") == ["Гэта так.", "Ён прыйшоў."]


def test_automatic_focus_can_be_switched_off():
    model, seen = focus_model(), []
    forward = model.forward
    model.forward = lambda *args, **more: (seen.append((more["focus"], more["focus_strength"])), forward(*args, **more))[1]
    speak(model, "Я купіла машыну. Я *вельмі* рада.", "MALE1", auto_focus=False)
    speak(model, "Я купіла машыну.", "MALE1")
    (none, _), (marked, strength), (automatic, _) = seen
    assert not none.any() and marked.sum() == 5 and strength == 1.0 and automatic is None


# --- the exported graph ----------------------------------------------------------------------------------------

@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_the_graph_takes_focus_marks_and_their_strength(tmp_path):
    runtime = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    model = focus_model()
    record = export_onnx(model, tmp_path / "model.onnx")
    assert record["inputs"][-2:] == ["focus", "focus_strength"]
    session = runtime.InferenceSession(str(tmp_path / "model.onnx"), providers=["CPUExecutionProvider"])
    single = SingleUtterance(model)
    one, heard = torch.ones(1), {}
    for name, text, strength in (("first", "*Я* купіла новую машыну.", 1.5), ("last", "Я купіла новую *машыну*.", 1.5),
                                 ("weak", "Я купіла новую *машыну*.", 0.5), ("automatic", "Я купіла новую машыну.", 1.0),
                                 ("none", "Я купіла новую машыну.", 1.0)):
        phonemes, focus = phonemize_with_focus(text)
        ids = torch.tensor([phonemes.ids])
        marks = torch.tensor([focus]) if focus else torch.full_like(ids, -1 if name == "automatic" else 0)
        stress, voice = torch.tensor([phonemes.stress]), torch.tensor([1])
        feed = dict(zip(input_names(model), (ids, stress, voice, one, torch.zeros(1), one, marks, torch.tensor([strength]))))
        audio, counts = session.run(None, {key: value.numpy() for key, value in feed.items()})
        with torch.no_grad():
            ours, our_counts = single(*feed.values())
        wave, _, info = model(ids, stress, torch.tensor([ids.shape[1]]), voice, focus_strength=strength,
                              focus=None if name == "automatic" else marks)
        assert np.array_equal(counts, our_counts.numpy()) and np.array_equal(counts, info.frame_counts.numpy())
        assert np.allclose(audio, ours.numpy(), atol=2e-4) and np.allclose(audio, wave.numpy(), atol=2e-4)
        heard[name] = audio
    versions = list(heard.values())[:3] + [heard["none"]]
    assert all(a.shape != b.shape or np.abs(a - b).max() > 1e-4 for i, a in enumerate(versions) for b in versions[:i])


# --- the stages on Modal ---------------------------------------------------------------------------------------

@pytest.fixture
def pipeline(monkeypatch, tmp_path):
    """train_modal.py with a stand-in for Modal, folders under tmp_path and recorded commands."""
    class Anything:
        def __getattr__(self, name):
            return lambda *args, **more: self

    class App(Anything):
        def function(self, **_):
            return lambda function: function

        def local_entrypoint(self):
            return lambda function: function

    modal = types.ModuleType("modal")
    modal.App, modal.Image, modal.Volume = (lambda name: App()), Anything(), Anything()
    modal.Secret = Anything()
    monkeypatch.setitem(sys.modules, "modal", modal)
    spec = importlib.util.spec_from_file_location("train_modal_under_test", ROOT / "train_modal.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    volume, local = tmp_path / "vol", tmp_path / "local"
    monkeypatch.setattr(module, "VOL_WORK", volume)
    monkeypatch.setattr(module, "LOCAL_WORK", local)
    monkeypatch.setattr(module, "FOCUS_CONFIG_PATH", ROOT / "config_be_focus.json")
    monkeypatch.setattr(module, "_restore_features_tar", lambda tar, work: work / "features")
    monkeypatch.setattr(module, "_rewrite_annotation_roots", lambda annotations, features: None)
    module.commands = []
    monkeypatch.setattr(module.subprocess, "run", lambda command, **_: module.commands.append(command))
    for name in ("acoustic", "vocoder-384x8"):
        (volume / "runs" / name).mkdir(parents=True)
    (volume / "runs/acoustic/last.pt").write_bytes(b"finished")
    (volume / "runs/acoustic/inference.pt").write_bytes(b"finished")
    (volume / "config_be.json").write_text((ROOT / "config_be.json").read_text(encoding="utf-8"), encoding="utf-8")
    for name in ("vocoder-0250000.pt", "last.pt"):
        (volume / "runs/vocoder-384x8" / name).write_bytes(b"v")
    return module


def value_of(command, flag):
    return command[command.index(flag) + 1]


def test_the_focus_run_starts_from_the_finished_one_and_is_resumed(pipeline):
    labels = json.dumps({"a": [[1, 3]]}).encode()
    start = dict(run_name="acoustic-focus", start_from_run="acoustic", focus_labels=labels)
    pipeline.train_acoustic(**start)
    command = pipeline.commands[-1]
    assert Path(value_of(command, "--start-from")).read_bytes() == b"finished" and "--resume" not in command
    assert Path(value_of(command, "--focus")).read_bytes() == labels
    assert json.loads(Path(value_of(command, "--config")).read_text())["prosody_focus"] is True
    output = Path(value_of(command, "--output"))
    assert output.name == "acoustic-focus" and not any(output.iterdir())    # the trainer refuses a folder with files

    (pipeline.VOL_WORK / "runs/acoustic-focus/last.pt").write_bytes(b"half way")
    pipeline.train_acoustic(**start)
    command = pipeline.commands[-1]
    assert Path(value_of(command, "--resume")).read_bytes() == b"half way" and "--start-from" not in command
    with pytest.raises(ValueError, match="other focus labels"):
        pipeline.train_acoustic(**{**start, "focus_labels": b"{}"})
    with pytest.raises(ValueError, match="itself"):
        pipeline.train_acoustic(run_name="acoustic", start_from_run="acoustic")
    assert (pipeline.VOL_WORK / "runs/acoustic/last.pt").read_bytes() == b"finished"


def test_generator_stages_see_the_labels_of_their_acoustic_run_only(pipeline):
    pipeline._keep_focus_labels("acoustic-focus", b'{"a": []}')
    (pipeline.VOL_WORK / "runs/acoustic-focus").mkdir()
    (pipeline.VOL_WORK / "runs/acoustic-focus/inference.pt").write_bytes(b"f")
    side_file = pipeline.LOCAL_WORK / "focus.json"
    pipeline.train_head(acoustic_run="acoustic-focus", run_name="head-focus")
    assert side_file.exists()
    pipeline.train_head()                                    # the old model takes no focus marks
    assert not side_file.exists()
    pipeline.train_flow(acoustic_run="acoustic-focus", head_run="head-focus", run_name="flow-focus")
    assert side_file.exists()
    pipeline.finetune_gen(acoustic_run="acoustic-focus", flow_run="flow-focus", run_name="vocoder_gan-focus")
    assert side_file.exists() and [Path(c[5]).name for c in pipeline.commands] == ["head-focus", "head", "flow-focus",
                                                                                 "vocoder_gan-focus"]


def test_every_focus_stage_keeps_away_from_the_released_model(pipeline, monkeypatch):
    calls = {}
    for name in ("train_acoustic", "focus_samples", "train_head", "train_flow", "finetune_gen", "export"):
        monkeypatch.setattr(pipeline, name, types.SimpleNamespace(remote=lambda _name=name, **more: calls.update({_name: more})))
    for stage in ("focus_acoustic", "focus_samples", "focus_head", "focus_flow", "focus_gan", "focus_export"):
        pipeline.main(stage=stage)
    assert len(calls) == 6 and calls["export"]["output"] == "focus"
    assert calls["train_acoustic"]["steps"] == 105000 and calls["train_acoustic"]["start_from_run"] == "acoustic"
    assert [calls[name]["run_name"] for name in ("train_acoustic", "train_head", "train_flow", "finetune_gen")] == [
        "acoustic-focus", "head-focus", "flow-focus", "vocoder_gan-focus"]
    for name in ("focus_samples", "train_head", "train_flow", "finetune_gen", "export"):
        assert calls[name]["acoustic_run"] == "acoustic-focus"
    assert calls["export"]["flow_run"] == "flow-focus" and calls["export"]["gan_run"] == "vocoder_gan"


# --- the GPU benchmark -----------------------------------------------------------------------------------------

def bench_run(pipeline, monkeypatch, code=0, printed="", speeds=(1.0, 1.0, 4.0, 4.2, 4.4)):
    """``_bench`` with a stand-in for the training process."""
    monkeypatch.setattr(pipeline, "_watch_gpu", lambda stop, samples, metrics: samples.extend(
        [(0, 5.0, 1024.0), (1, 90.0, 9000.0), (2, 40.0, 14336.0), (3, 60.0, 14336.0), (4, 0.0, 14336.0)]))
    monkeypatch.setitem(sys.modules, "resource", types.SimpleNamespace(
        RUSAGE_CHILDREN=0, getrusage=lambda _: types.SimpleNamespace(ru_maxrss=9 * 1024 ** 2)))

    def train(command, stdout, **_):
        pipeline.commands.append(command)
        stdout.write(printed)
        folder = Path(value_of(command, "--output"))
        folder.mkdir(parents=True)
        (folder / "metrics.jsonl").write_text("".join(
            json.dumps({"step": 85000 + 50 * n, "steps_per_second": speed}) + "\n"
            for n, speed in enumerate(speeds, 1)))
        return types.SimpleNamespace(returncode=code)

    monkeypatch.setattr(pipeline.subprocess, "run", train)
    return pipeline._bench("A10", b"{}", 400, 20000)


def test_the_benchmark_measures_the_command_of_the_real_run(pipeline, monkeypatch):
    pipeline.train_acoustic(run_name="acoustic-focus", start_from_run="acoustic", focus_labels=b"{}", learning_rate=1e-3,
                            checkpoint_every=2500)
    real = pipeline.commands.pop()
    before = sorted(p.relative_to(pipeline.VOL_WORK) for p in pipeline.VOL_WORK.rglob("*"))
    result = bench_run(pipeline, monkeypatch)
    ours = pipeline.commands.pop()
    for flag in ("--frames-per-batch", "--batch-rows-limit", "--learning-rate", "--oversample", "--max-parameters", "--seed"):
        assert value_of(ours, flag) == value_of(real, flag)
    assert "--bf16" in ours and "--lazy-read" in real and "--lazy-read" not in ours
    assert value_of(ours, "--steps") == "85400"
    assert sorted(p.relative_to(pipeline.VOL_WORK) for p in pipeline.VOL_WORK.rglob("*")) == before
    # Neither the first steps nor the validation before the last record are counted.
    assert result["steps_per_second"] == 4.2 and result["gpu_utilisation_percent"] == 50.0
    assert result["gpu_memory_peak_gib"] == 14.0 and result["memory_peak_gib"] == 9.0
    hourly = 0.99 + 8 * 0.0473 + 64 * 0.008
    assert result["dollars"] == round(20000 / 4.2 / 3600 * hourly, 2)


def test_a_card_that_is_too_small_is_reported(pipeline, monkeypatch, capsys):
    failed = bench_run(pipeline, monkeypatch, code=1, printed="torch.OutOfMemoryError: CUDA out of memory.")
    assert failed["ok"] is False and failed["reason"] == "out of GPU memory"
    good = {"gpu": "L40S", "ok": True, "steps_per_second": 4.1, "gpu_utilisation_percent": None, "gpu_memory_peak_gib": 30.0,
            "memory_peak_gib": 9.0, "hours": 1.36, "dollars": 3.91}

    def spawned(outcome):
        def get():
            if isinstance(outcome, Exception):
                raise outcome
            return outcome
        return types.SimpleNamespace(spawn=lambda *_: types.SimpleNamespace(get=get))

    monkeypatch.setattr(pipeline, "bench_a10", spawned(failed))
    monkeypatch.setattr(pipeline, "bench_l40s", spawned(good))
    monkeypatch.setattr(pipeline, "bench_h100", spawned(RuntimeError("no H100 free")))
    capsys.readouterr()
    pipeline.main(stage="focus_bench")
    printed = capsys.readouterr().out
    assert "A10    failed: out of GPU memory" in printed and "$3.91" in printed and "cheapest" not in printed
    monkeypatch.setattr(pipeline, "bench_a10", spawned(RuntimeError("no card")))
    pipeline.main(stage="focus_bench")
    assert "A10    failed: RuntimeError: no card" in capsys.readouterr().out
    monkeypatch.setattr(pipeline, "bench_a10", spawned({**good, "gpu": "A10", "dollars": 3.0}))
    pipeline.main(stage="focus_bench")
    printed = capsys.readouterr().out
    assert "cheapest: A10" in printed and "H100   failed: RuntimeError: no H100 free" in printed
    assert set(pipeline.GPU_PRICES) == {"A10", "L40S", "H100"}
    with pytest.raises(ValueError, match="bench-steps"):
        pipeline.main(stage="focus_bench", bench_steps=150)


# --- bent pitch for the head and the flow ----------------------------------------------------------------------

sys.path.insert(0, str(ROOT / "scripts"))


def test_focus_stages_train_on_bent_pitch_from_the_released_parts(pipeline, monkeypatch):
    for name in ("head", "flow"):
        (pipeline.VOL_WORK / "runs" / name).mkdir()
        (pipeline.VOL_WORK / "runs" / name / f"{name}.pt").write_bytes(name.encode())
    pipeline._keep_focus_labels("acoustic-focus", b"{}")
    remote = {name: types.SimpleNamespace(remote=getattr(pipeline, name)) for name in ("train_head", "train_flow", "finetune_gen")}
    plain = dict(remote)
    pipeline.train_head(), pipeline.train_flow(), pipeline.finetune_gen()
    released = [pipeline.commands.pop(0) for _ in range(3)]
    assert [value_of(c, "--head-prosody") for c in released] == ["own"] * 3 and not any("--init" in c for c in released)
    for name, call in plain.items():
        monkeypatch.setattr(pipeline, name, call)
    for stage in ("focus_head", "focus_flow", "focus_gan"):
        pipeline.main(stage=stage)
    head, flow, gan = pipeline.commands
    assert [value_of(c, "--head-prosody") for c in (head, flow, gan)] == ["bent", "bent", "matched"]
    assert Path(value_of(head, "--init")).read_bytes() == b"head" and Path(value_of(flow, "--init")).read_bytes() == b"flow"
    (pipeline.VOL_WORK / "runs/head/head.pt").unlink()
    with pytest.raises(FileNotFoundError, match="start from"):
        pipeline.main(stage="focus_head")


def spectrogram(sound):
    """A small linear-band stand-in for the vocos features, [B, 100, frames]."""
    power = torch.stft(sound, 1024, 256, window=torch.hann_window(1024), center=True, return_complex=True).abs()
    return torch.log(torch.nn.functional.adaptive_avg_pool1d(power.transpose(1, 2), 100).transpose(1, 2).clamp(min=1e-5))


@pytest.fixture
def spoken():
    """(untrained model, batch of two recordings of different length)"""
    torch.manual_seed(0)
    model = Network(Config(**{**SMALL, "has_focus_word": True, "prosody_focus": True})).eval()
    phones = [phonemize_with_focus(text)[0] for text in ("Мая сястра купіла *новую* машыну.", "Добры *дзень*.")]
    longest = max(map(len, phones))
    pad = lambda rows: torch.tensor([list(row) + [0] * (longest - len(row)) for row in rows])
    counts = pad([[6] * len(p) for p in phones])
    totals = counts.sum(1)
    frames = int(totals.max())
    mask = torch.arange(frames)[None] < totals[:, None]
    prosody = torch.stack((torch.full(mask.shape, -0.2), torch.ones(mask.shape), torch.zeros(mask.shape)), -1) * mask[..., None]
    batch = {"symbol_ids": pad([p.ids for p in phones]), "stress_ids": pad([p.stress for p in phones]), "frame_counts": counts,
             "symbols_per_row": torch.tensor([len(p) for p in phones]), "voice_ids": torch.tensor([0, 1]),
             "frames_per_row": totals, "prosody_frames": prosody, "mel_frames": torch.zeros(2, frames, 80),
             "focus_marks": torch.zeros_like(counts), "waveform": torch.randn(2, frames * 256) * 0.05 * mask.repeat_interleave(256, 1)}
    return model, batch


def test_a_bent_row_differs_in_pitch_only_and_the_others_stay_recordings(spoken):
    import bent_pitch
    model, batch = spoken
    before = {name: value.clone() for name, value in batch.items()}
    with torch.no_grad():
        plain = bent_pitch.training_batch(model, batch, spectrogram)
        none = bent_pitch.training_batch(model, batch, spectrogram, "bent", share=0.0)
        every = bent_pitch.training_batch(model, batch, spectrogram, "bent", share=1.0, generator=torch.Generator().manual_seed(1))
        short = next(seed for seed in range(99) if (torch.rand(2, generator=torch.Generator().manual_seed(seed)) < 0.5).tolist() == [False, True])
        some = bent_pitch.training_batch(model, batch, spectrogram, "bent", generator=torch.Generator().manual_seed(short))
    assert all(torch.equal(batch[name], value) for name, value in before.items())       # nothing is changed in place
    assert all(torch.equal(a, b) for a, b in zip(plain, none))
    acoustic, mask, prosody, target = every
    assert torch.equal(prosody[..., 1:], plain[2][..., 1:]) and torch.isfinite(target).all()
    moved = (prosody[..., 0] - plain[2][..., 0])[mask] * bent_pitch.SEMITONES
    assert 1.0 < float(moved.abs().mean()) <= bent_pitch.LARGEST_BEND + 1e-3
    assert not torch.allclose(acoustic, plain[0]) and not torch.allclose(target[mask], plain[3][mask])
    assert all(torch.equal(a[0], b[0]) for a, b in zip(some, plain)) and not torch.equal(some[2][1], plain[2][1])


def test_the_following_measure_and_the_model_it_needs(spoken):
    import bent_pitch
    model, batch = spoken
    drawn = lambda acoustic, prosody, mask: bent_pitch._drawn(model, acoustic, prosody, mask, spectrogram)
    deaf = lambda acoustic, prosody, mask: torch.zeros(*mask.shape, 100)
    assert bent_pitch.pitch_following(model, deaf, [batch], spectrogram) == 0.0
    assert bent_pitch.pitch_following(model, drawn, [batch], spectrogram) > 0.5      # the noise of the two sounds differs
    del model.source_filter_stage
    with pytest.raises(ValueError, match="source-filter"):
        bent_pitch.training_batch(model, batch, spectrogram)


# --- the stress rule -------------------------------------------------------------------------------------------

def emphasised(levels, marked, closing=(), strength=1.0):
    """Change of (pitch in semitones, loudness in dB) in the middle of every symbol of 20 frames."""
    from liltts.network import SEMITONES, emphasise, focus_regions
    count = len(levels)
    marks = torch.tensor([[int(i in marked) for i in range(count)]])
    ends = torch.tensor([[i in closing for i in range(count)]])
    source = torch.arange(count).repeat_interleave(20)[None]
    pitch = torch.tensor(levels, dtype=torch.float32)[source] / SEMITONES
    before = torch.stack((pitch, torch.ones_like(pitch), torch.zeros_like(pitch)), -1)
    change = emphasise(before, marks, focus_regions(marks, ends), ends, source, strength, 2.0) - before
    assert float(change[..., 1].abs().max()) == 0.0
    middle = change[0, 10::20]
    return (middle[:, 0] * SEMITONES).tolist(), (middle[:, 2] * 2.0 * 8.685889638).tolist()


def test_a_word_rises_as_far_as_it_must_and_never_too_far():
    from liltts.network import FOCUS_LEAD, FOCUS_REST_DROP, FOCUS_RISE
    near = lambda values, wanted: values == pytest.approx(wanted, abs=0.02)
    pitch, loud = emphasised([0, -1, 0], {1})
    assert near(pitch, [-FOCUS_REST_DROP, 1 + FOCUS_LEAD - FOCUS_REST_DROP, -FOCUS_REST_DROP]) and near(loud, [0, 2, -1])
    assert near(emphasised([0, -9, -9], {1})[0][1:2], [FOCUS_RISE[1]])       # far below the rest: no leap of an octave
    assert near(emphasised([9, 0, 0], {0})[0][:1], [FOCUS_RISE[0]])          # already the highest: hardly raised
    half = emphasised([0, -1, 0], {1}, strength=0.5)[0]
    assert near(half, [value / 2 for value in pitch])
    # Two words of one sentence are judged one by one; the other sentence is left alone.
    pitch, loud = emphasised([0, -1, 0, -3, 0, 5, 5], {1, 3}, closing={4})
    assert near(pitch, [-1.5, 2.5, -1.5, 4.5, -1.5, 0, 0]) and near(loud[5:], [0, 0])


def test_the_rule_is_for_words_the_caller_marks(monkeypatch):
    import liltts.network as network
    model, calls, rule = focus_model(), [], network.emphasise
    monkeypatch.setattr(network, "emphasise", lambda *args, **more: (calls.append(1), rule(*args, **more))[1])
    phonemes, focus = phonemize_with_focus(TEXT)
    row = [torch.tensor([phonemes.ids]), torch.tensor([phonemes.stress]), torch.tensor([len(phonemes)]), torch.tensor([0])]
    model(*row), model(*row, focus=torch.zeros(1, len(phonemes), dtype=torch.long))
    assert not calls
    model(*row, focus=torch.tensor([focus]))
    assert calls
