"""Мінімальны лакальны вэб-інтэрфейс для беларускага TTS (Small_BE_TTS_good)."""

import json
import time
from functools import lru_cache
from pathlib import Path

import gradio as gr
import numpy as np

from liltts.belg2p_backend import normalize_text
from liltts.ipa_input import UnknownPhonemes, read_ipa, split_ipa, to_ipa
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
from liltts.text import MARK, UnreadableText, phonemize, phonemize_with_focus

ROOT = Path(__file__).resolve().parent
CHECKPOINT_PATH = ROOT / "checkpoints" / "inference.pt"
ACOUSTIC_PATH = ROOT / "checkpoints" / "acoustic" / "inference.pt"
ONNX_PATH = ROOT / "model.onnx"
META_PATH = ROOT / "model.json"

BACKEND_ONNX = "ONNX Runtime (model.onnx)"
BACKEND_TORCH = "PyTorch (checkpoints/inference.pt)"
INPUT_TEXT, INPUT_IPA = "Тэкст", "Фанемы (IPA)"

EXAMPLES = [
    ["Добры дзень! Як вашы справы?", "MALE1", INPUT_TEXT],
    ["Добры дзень! Як вашы справы?", "FEMALE1", INPUT_TEXT],
    ["Усе людзі нараджаюцца свабоднымі і роўнымі ў сваёй годнасці і правах.", "MALE1", INPUT_TEXT],
    ["Сёння мы гаворым [speed=0.82]крыху павольней і выразней[/speed], а потым звычайна.", "FEMALE1", INPUT_TEXT],
    ["dˈɔbrɨ d͡zʲˈɛnʲ! jak vˈaʂɨ sprˈavɨ?", "MALE1", INPUT_IPA],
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


@lru_cache(maxsize=1)
def load_acoustic():
    from liltts.checkpoint import load_checkpoint

    return load_checkpoint(str(ACOUSTIC_PATH), device="cpu")


def has_focus(backend: str) -> bool:
    return "focus" in load_onnx()[1]["inputs"] if backend == BACKEND_ONNX else load_torch().has_focus


def read_as(text: str, spoken: str, limit: int = 400) -> str:
    """Як прачытаны тэкст, калі нармалізацыя змяніла ў ім словы."""
    if spoken.replace("ʼ", "'").split() == text.replace("ʼ", "'").replace("’", "'").split():
        return ""
    return f"Прачытана так: «{spoken if len(spoken) <= limit else spoken[:limit] + '…'}»"


def run_onnx(phonemes, focus, voice: str, rate, pitch_shift: float, pitch_range: float, auto_focus: bool,
             focus_strength: float) -> np.ndarray:
    """Адно выказванне праз ONNX. ``rate`` — хуткасць для кожнага сімвала."""
    session, meta = load_onnx()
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
            "voice": np.array([meta["voices"].index(voice)], dtype=np.int64),
            "speed": np.array(rate, dtype=np.float32),
            "pitch_shift": np.array([pitch_shift], dtype=np.float32),
            "pitch_range": np.array([pitch_range], dtype=np.float32),
        },
    )
    return audio[0].astype(np.float32)


def speak_ipa(text: str, backend: str, voice: str, speed: float, pitch_shift: float, pitch_range: float,
              auto_focus: bool, focus_strength: float):
    """Агучвае гатовыя фанемы, без нармалізацыі і фанемізатара."""
    if backend == BACKEND_ONNX:
        meta = load_onnx()[1]
        limit, sample_rate = int(meta["max_tokens"]), int(meta["sample_rate"])
    else:
        config = load_torch().config
        limit, sample_rate = config.symbol_limit, config.sampling_rate_hz
    waves, spoken = [], []

    def say(piece: str):
        phonemes, focus = read_ipa(piece)
        if len(phonemes) > limit - BROWSER_MARGIN:
            if "*" in piece:
                raise ValueError("сказ з зорачкамі занадта доўгі, падзяліце яго")
            for part in cut_piece(piece):
                say(part)
            return
        if backend == BACKEND_ONNX:
            wave = run_onnx(phonemes, focus, voice, [speed] * len(phonemes), pitch_shift, pitch_range,
                            auto_focus, focus_strength)
        else:
            from liltts.speak import synthesize

            model = load_torch()
            strength = focus_strength if focus is not None else 1.0
            if not model.has_focus:
                focus = None
            elif focus is None and not auto_focus:
                focus = [0] * len(phonemes)
            wave, _ = synthesize(model, phonemes, voice, speed=speed, pitch_shift=pitch_shift,
                                 pitch_range=pitch_range, focus=focus, focus_strength=strength, seed=len(spoken))
        waves.append(wave)
        spoken.append(phonemes)

    for sentence in split_ipa(text):
        say(sentence)
    if not spoken:
        raise UnreadableText("няма фанем")
    return limit_peak(np.concatenate(waves), PEAK), spoken, sample_rate


def speak_onnx(text: str, voice: str, speed: float, pitch_shift: float, pitch_range: float,
               auto_focus: bool = False, focus_strength: float = MARKED_FOCUS_STRENGTH):
    meta = load_onnx()[1]
    voices = meta["voices"]
    if voice not in voices:
        raise ValueError(f"Невядомы голас: {voice!r}")
    cap = int(meta["max_tokens"]) - BROWSER_MARGIN
    sample_rate = int(meta["sample_rate"])

    plain_text, changes = read_speed_tags(normalize_text(text))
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
            phonemes, focus = phonemize_with_focus(with_marks, normalize=False)
        except UnreadableText:
            return
        if len(phonemes) <= cap:
            rate = []
            steps = [0] + phonemes.marks + [len(phonemes)]
            for seg_factor, start, stop in zip([factor] + later, steps, steps[1:]):
                val = min(max(speed * seg_factor, SPEED_RANGE[0]), SPEED_RANGE[1])
                rate.extend([val] * (stop - start))
            waves.append(run_onnx(phonemes, focus, voice, rate, pitch_shift, pitch_range, auto_focus, focus_strength))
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
                  auto_focus: bool = False, focus_strength: float = MARKED_FOCUS_STRENGTH, kind: str = INPUT_TEXT):
    if not text or not text.strip():
        return None, "Увядзіце тэкст або фанемы для агучвання.", ""

    try:
        plain_text, changes = read_speed_tags(text)
    except ValueError as err:
        return None, f"Памылка ў тэгах хуткасці: {err}", ""
    if kind == INPUT_IPA and changes:
        return None, "Тэгі `[speed]` працуюць толькі з тэкстам. Для фанем ёсць паўзунок хуткасці.", ""
    if kind == INPUT_IPA and text.count("*") % 2:
        return None, "Адна з зорачак `*` без пары.", ""

    changed = read_as(text, normalize_text(text)) if kind == INPUT_TEXT else ""
    warning = f" | {changed}" if changed else ""

    if "*" in plain_text and not has_focus(backend):
        warning += " | Увага: гэтая мадэль не ўмее лагічнага націску, зорачкі ігнаруюцца."

    t0 = time.perf_counter()
    try:
        if kind == INPUT_IPA:
            wav, utterances, sr = speak_ipa(text, backend, voice, float(speed), float(pitch_shift), float(pitch_range),
                                            bool(auto_focus), float(focus_strength))
        elif backend == BACKEND_ONNX:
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
    except UnknownPhonemes as err:
        return None, f"Мадэль не ведае такіх сімвалаў: {' '.join(err.characters)}", ""
    except UnreadableText:
        wanted = "фанемы ў IPA" if kind == INPUT_IPA else "беларускі тэкст літарамі"
        return None, f"Няма чаго агучваць: патрэбны {wanted}." + warning, ""
    except Exception as err:
        return None, f"Памылка сінтэзу: {err}", ""

    elapsed = time.perf_counter() - t0
    duration = len(wav) / sr if sr else 0.0
    rtf = duration / elapsed if elapsed > 0 else 0.0
    pcm16 = (np.clip(wav, -1.0, 1.0) * 32767.0).astype(np.int16)
    ipa = "\n".join(to_ipa(u) for u in utterances)
    status = (
        f"Гатова: {duration:.2f} с ({len(utterances)} вык.), "
        f"сінтэз за {elapsed:.2f} с ({rtf:.1f}× хутчэй за рэальны час), {sr} Гц."
        + warning
    )
    return (sr, pcm16), status, ipa


DUB_SAME, DUB_PHRASES = "Той самы тэкст (па-беларуску)", "Пераклад з іншай мовы (па фразах)"


def phrase_report(result) -> str:
    rows = ["| Фраза | Месца ў запісе, с | Гучыць, с | Тэмп | Вышыня, паўтоны | Размах | Гучнасць, дБ |", "|---|---|---|---|---|---|---|"]
    for number, phrase in enumerate(result.phrases, 1):
        rows.append(f"| {number} | {phrase.start:.2f}–{phrase.stop:.2f} | {phrase.spoken:.2f} | {phrase.tempo:.2f}× | "
                    f"{phrase.register:+.1f} | {phrase.span:.2f}× | {phrase.loudness:+.1f} |")
    report = "\n\n" + "\n".join(rows)
    long = [str(number) for number, phrase in enumerate(result.phrases, 1) if phrase.crowded]
    if long:
        report += f"\n\n**Увага:** задоўгі пераклад, фраза {', '.join(long)}: голас паскораны. Скараціце тэкст."
    if result.unsure:
        report += "\n\n**Увага:** паўзы ў запісе не дзеляць яго адназначна на столькі фраз. Праверце час у табліцы."
    return report


def dub_ui(reference: str | None, text: str, voice: str, mode: str = DUB_SAME):
    """Агучвае тэкст з прасодыяй запісу: пакадрава (той самы тэкст) або па фразах (пераклад)."""
    from liltts.dub import dub, read_reference
    from liltts.dub_phrases import dub_phrases, split_phrases
    from liltts.network import TooManyFrames

    if not reference:
        return None, "Загрузіце запіс."
    if not text or not text.strip():
        return None, "Увядзіце тэкст."

    t0 = time.perf_counter()
    try:
        read = normalize_text(text)
        pieces = split_phrases(read) if mode == DUB_PHRASES else [add_final_mark(read)]
        spoken = [phonemize(piece, normalize=False) for piece in pieces]
        model = load_acoustic()
        sr = model.config.sampling_rate_hz
        try:
            samples = read_reference(reference, sr)
        except Exception as err:
            return None, f"Не ўдалося прачытаць запіс (паспрабуйце WAV, MP3 або FLAC): {err}"
        vocoder = load_torch() if CHECKPOINT_PATH.exists() else None
        if mode == DUB_PHRASES:
            result = dub_phrases(model, spoken, voice, samples, vocoder)
        else:
            result = dub(model, spoken[0], voice, samples, vocoder)
    except UnreadableText:
        return None, "Няма чаго агучваць: патрэбны беларускі тэкст літарамі."
    except TooManyFrames:
        limit = model.config.frame_limit * model.config.frame_shift_samples // sr
        if mode == DUB_PHRASES:
            return None, f"Адна з фраз даўжэйшая за {limit} с. Падзяліце яе."
        return None, f"Запіс занадта доўгі ({len(samples) / sr:.1f} с): можна да {limit} с. Абрэжце яго."
    except Exception as err:
        message = str(err)
        if "no voice" in message or "is empty" in message:
            message = "у запісе не знойдзены голас."
        elif "phrases" in message and "pauses" in message:
            found = message.rsplit(" ", 1)[-1]
            message = f"у тэксце фраз: {len(spoken)}, а паўзы дзеляць запіс толькі на {found}. Аб'яднайце радкі тэксту."
        elif "no phrases" in message:
            message = "няма чаго агучваць."
        elif "too short" in message:
            message = "запіс занадта кароткі для гэтага тэксту."
        elif "symbols in one utterance" in message:
            message = "тэкст занадта доўгі для аднаго запісу."
        return None, f"Памылка: {message}"

    wav = limit_peak(result.samples, PEAK)
    pcm16 = (np.clip(wav, -1.0, 1.0) * 32767.0).astype(np.int16)
    status = f"Гатова: {len(wav) / sr:.2f} с, сінтэз за {time.perf_counter() - t0:.2f} с, {sr} Гц."
    if mode == DUB_PHRASES:
        status += phrase_report(result)
    elif result.doubtful:
        status += "\n\n**Увага:** тэкст дрэнна супадае з запісам. Праверце, ці сказана там менавіта гэта і ці няма шуму."
    changed = read_as(text, read)
    if changed:
        status += f"\n\n{changed}"
    return (sr, pcm16), status


def build_dub_tab(voices: list[str]) -> None:
    gr.Markdown(
        "Загрузіце запіс: адзін дыктар, без музыкі.\n"
        "- **Той самы тэкст:** дакладна тое, што сказана ў запісе, да 32 с. Голас паўторыць працягласці, мелодыю і гучнасць.\n"
        "- **Пераклад:** кожная фраза запісу з новага радка. Голас возьме паўзы, даўжыню, вышыню, размах, гучнасць і канцы фраз."
    )
    dub_mode_in = gr.Radio(choices=[DUB_SAME, DUB_PHRASES], value=DUB_SAME, label="Рэжым")
    reference_in = gr.Audio(label="Запіс", type="filepath", sources=["upload", "microphone"])
    dub_text_in = gr.Textbox(
        label="Тэкст",
        placeholder="Тэкст запісу або пераклад, кожная фраза з новага радка...",
        lines=4,
    )
    dub_voice_in = gr.Radio(choices=voices, value=voices[0], label="Голас")
    dub_btn = gr.Button("Агучыць з прасодыяй запісу", variant="primary")
    dub_audio_out = gr.Audio(label="Вынік (24 кГц)", type="numpy", format="wav", autoplay=False, interactive=False)
    dub_status_out = gr.Markdown("")
    dub_btn.click(dub_ui, inputs=[reference_in, dub_text_in, dub_voice_in, dub_mode_in], outputs=[dub_audio_out, dub_status_out])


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

        with gr.Tabs():
            with gr.Tab("Сінтэз"):
                kind_in = gr.Radio(
                    choices=[INPUT_TEXT, INPUT_IPA], value=INPUT_TEXT, label="Што на ўваходзе",
                    info="Фанемы: ˈ перад націскной галоснай, словы праз прабел, напрыклад dˈɔbrɨ d͡zʲˈɛnʲ! "
                         "Узор можна скапіяваць з поля «Фанемы (IPA)» пад вынікам.",
                )
                text_in = gr.Textbox(
                    label="Тэкст",
                    placeholder="Увядзіце беларускі тэкст...",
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
                    ipa_out = gr.Textbox(show_label=False, lines=3, interactive=False, buttons=["copy"])

                gr.Examples(
                    examples=EXAMPLES,
                    inputs=[text_in, voice_in, kind_in],
                    label="Прыклады",
                )

                inputs = [text_in, backend_in, voice_in, speed_in, pitch_shift_in, pitch_range_in,
                          auto_focus_in, focus_strength_in, kind_in]
                outputs = [audio_out, status_out, ipa_out]
                btn.click(synthesize_ui, inputs=inputs, outputs=outputs)
                text_in.submit(synthesize_ui, inputs=inputs, outputs=outputs)

            if ACOUSTIC_PATH.exists():
                with gr.Tab("Прасодыя з запісу"):
                    build_dub_tab(voices)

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
