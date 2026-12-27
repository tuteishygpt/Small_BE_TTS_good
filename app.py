"""Мінімальны лакальны вэб-інтэрфейс для беларускага TTS (Small_BE_TTS_good)."""

import json
import time
from functools import lru_cache
from pathlib import Path

import gradio as gr
import numpy as np

from liltts.belg2p_backend import needs_normalization
from liltts.network import SPEED_RANGE
from liltts.speak import (
    BROWSER_MARGIN,
    MARKED_FOCUS_STRENGTH,
    PEAK,
    add_final_mark,
    cut_piece,
    limit_peak,
    read_speed_tags,
    split_sentences,
)
from liltts.text import MARK, UnreadableText, phonemize_with_focus

ROOT = Path(__file__).resolve().parent
CHECKPOINT_PATH = ROOT / "checkpoints" / "inference.pt"
ONNX_PATH = ROOT / "model.onnx"
META_PATH = ROOT / "model.json"

BACKEND_ONNX = "ONNX Runtime (model.onnx)"
BACKEND_TORCH = "PyTorch (checkpoints/inference.pt)"

EXAMPLES = [
    ["Добры дзень! Як вашы справы?", "MALE1"],
    ["Добры дзень! Як вашы справы?", "FEMALE1"],
    ["Усе людзі нараджаюцца свабоднымі і роўнымі ў сваёй годнасці і правах.", "MALE1"],
    ["Сёння мы гаворым [speed=0.82]крыху павольней і выразней[/speed], а потым звычайна.", "FEMALE1"],
]


@lru_cache(maxsize=1)
def load_onnx():
    import onnxruntime as ort

    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    return session, meta


@lru_cache(maxsize=1)
def load_torch():
    from liltts.checkpoint import load_checkpoint

    return load_checkpoint(str(CHECKPOINT_PATH), device="cpu")


def has_focus(backend: str) -> bool:
    return "focus" in load_onnx()[1]["inputs"] if backend == BACKEND_ONNX else load_torch().has_focus


def speak_onnx(text: str, voice: str, speed: float, pitch_shift: float, pitch_range: float,
               auto_focus: bool = False, focus_strength: float = MARKED_FOCUS_STRENGTH):
    session, meta = load_onnx()
    voices = meta["voices"]
    if voice not in voices:
        raise ValueError(f"Невядомы голас: {voice!r}")
    voice_id = voices.index(voice)
    cap = int(meta["max_tokens"]) - BROWSER_MARGIN
    sample_rate = int(meta["sample_rate"])

    plain_text, changes = read_speed_tags(text)
    waves, spoken = [], []

    def marked(piece: str, first: int):
        inside = [(at - first, factor) for at, factor in changes if first < at < first + len("".join(piece.split()))]
        start = [factor for at, factor in changes if at <= first]
        out, count, wanted = [], 0, [at for at, _ in inside]
        for char in piece:
            if not char.isspace():
                out.extend(MARK for at in wanted if at == count)
                count += 1
            out.append(char)
        return "".join(out), (start[-1] if start else 1.0), [factor for _, factor in inside]

    def say(piece: str, first: int):
        with_marks, factor, later = marked(piece, first) if changes else (piece, 1.0, [])
        try:
            phonemes, focus = phonemize_with_focus(with_marks)
        except UnreadableText:
            return
        if len(phonemes) <= cap:
            rate = []
            steps = [0] + phonemes.marks + [len(phonemes)]
            for seg_factor, start, stop in zip([factor] + later, steps, steps[1:]):
                val = min(max(speed * seg_factor, SPEED_RANGE[0]), SPEED_RANGE[1])
                rate.extend([val] * (stop - start))
            further = {}
            if "focus" in meta["inputs"]:
                # -1 asks the model to choose the words itself; zeros are a sentence without logical stress.
                marks = focus if focus is not None else [-1 if auto_focus else 0] * len(phonemes)
                further["focus"] = np.array([marks], dtype=np.int64)
                further["focus_strength"] = np.array([focus_strength if focus is not None else 1.0], dtype=np.float32)
            audio, _ = session.run(
                None,
                {
                    **further,
                    "tokens": np.array([phonemes.ids], dtype=np.int64),
                    "stress": np.array([phonemes.stress], dtype=np.int64),
                    "voice": np.array([voice_id], dtype=np.int64),
                    "speed": np.array(rate, dtype=np.float32),
                    "pitch_shift": np.array([pitch_shift], dtype=np.float32),
                    "pitch_range": np.array([pitch_range], dtype=np.float32),
                },
            )
            waves.append(audio[0].astype(np.float32))
            phonemes.marks = []
            spoken.append(phonemes)
            return
        for part in cut_piece(piece):
            say(part, first)
            first += len("".join(part.split()))

    full_text = add_final_mark(plain_text)
    squeezed, after = "".join(full_text.split()), 0
    for sentence in split_sentences(full_text):
        core = "".join(sentence.split())
        first = squeezed.find(core, after)
        first = after if first < 0 else first
        after = first + len(core)
        say(sentence, first)

    if not spoken:
        raise UnreadableText("Няма чаго агучваць: патрэбны беларускі тэкст літарамі.")
    return limit_peak(np.concatenate(waves), PEAK), spoken, sample_rate


def synthesize_ui(text: str, backend: str, voice: str, speed: float, pitch_shift: float, pitch_range: float,
                  auto_focus: bool = False, focus_strength: float = MARKED_FOCUS_STRENGTH):
    if not text or not text.strip():
        return None, "Увядзіце тэкст для агучвання.", ""

    try:
        plain_text, _ = read_speed_tags(text)
    except ValueError as err:
        return None, f"Памылка ў тэгах хуткасці: {err}", ""

    norm_issue = needs_normalization(plain_text.replace("*", ""))
    warning = ""
    if norm_issue is not None:
        reason, piece = norm_issue
        warning = f" | Увага: знайдзена «{piece}» ({reason}) — лічбы, скароты і лацінку лепш пісаць словамі."

    if "*" in plain_text and not has_focus(backend):
        warning += " | Увага: гэтая мадэль не ўмее лагічнага націску, зорачкі ігнаруюцца."

    t0 = time.perf_counter()
    try:
        if backend == BACKEND_ONNX:
            wav, utterances, sr = speak_onnx(text, voice, float(speed), float(pitch_shift), float(pitch_range),
                                             bool(auto_focus), float(focus_strength))
        else:
            from liltts.speak import speak

            model = load_torch()
            wav, utterances = speak(
                model,
                text,
                voice,
                peak=PEAK,
                speed=float(speed),
                pitch_shift=float(pitch_shift),
                pitch_range=float(pitch_range),
                auto_focus=bool(auto_focus),
                focus_strength=float(focus_strength) if "*" in plain_text else None,
            )
            sr = model.config.sampling_rate_hz
    except UnreadableText:
        return None, "Няма чаго агучваць: патрэбны беларускі тэкст літарамі." + warning, ""
    except Exception as err:
        return None, f"Памылка сінтэзу: {err}", ""

    elapsed = time.perf_counter() - t0
    duration = len(wav) / sr if sr else 0.0
    rtf = duration / elapsed if elapsed > 0 else 0.0
    pcm16 = (np.clip(wav, -1.0, 1.0) * 32767.0).astype(np.int16)
    ipa = "\n".join(" ".join(u.symbols) for u in utterances)
    status = (
        f"Гатова: {duration:.2f} с ({len(utterances)} вык.), "
        f"сінтэз за {elapsed:.2f} с ({rtf:.1f}× хутчэй за рэальны час), {sr} Гц."
        + warning
    )
    return (sr, pcm16), status, ipa


def build_demo() -> gr.Blocks:
    backends = []
    if ONNX_PATH.exists() and META_PATH.exists():
        backends.append(BACKEND_ONNX)
    if CHECKPOINT_PATH.exists():
        backends.append(BACKEND_TORCH)
    if not backends:
        raise FileNotFoundError("Не знойдзены model.onnx/model.json і checkpoints/inference.pt")

    voices = json.loads(META_PATH.read_text(encoding="utf-8"))["voices"] if META_PATH.exists() else ["MALE1", "FEMALE1"]

    with gr.Blocks(title="Беларускі TTS — Small_BE_TTS_good") as demo:
        gr.Markdown(
            "## Беларускі сінтэз маўлення (`Small_BE_TTS_good`)\n"
            "Лакальны запуск. Падтрымліваюцца `[speed=0.85]фрагмент[/speed]` і націск праз камбінаваны знак `́` (U+0301). "
            "Лагічны націск: `Я *ўчора* купіла машыну` (калі мадэль яго ўмее)."
        )

        text_in = gr.Textbox(
            label="Тэкст",
            placeholder="Увядзіце беларускі тэкст (лічбы і скароты пішыце словамі)...",
            value="Добры дзень! Як вашы справы?",
            lines=4,
        )

        with gr.Row():
            voice_in = gr.Radio(choices=voices, value=voices[0], label="Голас")
            backend_in = gr.Dropdown(choices=backends, value=backends[0], label="Рухавік")

        with gr.Row():
            speed_in = gr.Slider(0.5, 2.0, value=1.0, step=0.05, label="Хуткасць")
            pitch_shift_in = gr.Slider(
                -0.35, 0.35, value=0.0, step=0.01,
                label="Зрух тону (log)", info="0.0578 ≈ 1 паўтон",
            )
            pitch_range_in = gr.Slider(0.5, 1.8, value=1.0, step=0.05, label="Дыяпазон інтанацыі")

        with gr.Row():
            focus_strength_in = gr.Slider(0.0, 3.0, value=MARKED_FOCUS_STRENGTH, step=0.1,
                                          label="Сіла лагічнага націску", info="Для слоў у *зорачках*")
            auto_focus_in = gr.Checkbox(value=False, label="Аўтаматычны лагічны націск",
                                        info="Без зорачак мадэль сама выбера слова ў сказе")

        btn = gr.Button("Агучыць", variant="primary")
        audio_out = gr.Audio(label="Аўдыя (24 кГц)", type="numpy", format="wav", autoplay=False)
        status_out = gr.Markdown("")
        with gr.Accordion("Фанемы (IPA)", open=False):
            ipa_out = gr.Textbox(show_label=False, lines=3, interactive=False)

        gr.Examples(
            examples=EXAMPLES,
            inputs=[text_in, voice_in],
            label="Прыклады",
        )

        inputs = [text_in, backend_in, voice_in, speed_in, pitch_shift_in, pitch_range_in,
                  auto_focus_in, focus_strength_in]
        outputs = [audio_out, status_out, ipa_out]
        btn.click(synthesize_ui, inputs=inputs, outputs=outputs)
        text_in.submit(synthesize_ui, inputs=inputs, outputs=outputs)

    return demo


if __name__ == "__main__":
    if ONNX_PATH.exists() and META_PATH.exists():
        load_onnx()
    build_demo().launch(
        server_name="127.0.0.1",
        server_port=7860,
        theme=gr.themes.Soft(),
        inbrowser=False,
    )
