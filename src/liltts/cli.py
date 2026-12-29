"""Command line: speak, dub, the exports, subset-voices, the data tools (prepare, annotate, parameters, evaluate)
and training (train, container)."""

import argparse
import os
import sys
from pathlib import Path

from .export import DEFAULT_OPSET
from .speak import STYLE_STRENGTH
from .text import AUTO_STRESS_VARIABLE, FRONTEND_NAME, UnreadableText, select_frontend


def _speak(args, parser):
    import numpy as np
    import soundfile
    from .checkpoint import load_checkpoint
    from .speak import PEAK, limit_peak, speak

    if args.frontend is not None:
        select_frontend(args.frontend)
    model = load_checkpoint(args.checkpoint, args.device, args.accept_other_frontend)
    voices = model.config.voice_names
    if args.list_voices:
        print(" ".join(voices))
        return 0
    voice = voices[0] if args.voice is None else args.voice
    if voice not in voices:
        parser.error(f"unknown voice {voice!r}; available: {', '.join(voices)}")
    if args.no_auto_stress:
        os.environ[AUTO_STRESS_VARIABLE] = "0"
    text = args.text if args.text is not None else Path(args.text_file).read_text(encoding="utf-8")
    try:
        raw, utterances = speak(model, text, voice, peak=None, style=args.style, style_strength=args.style_strength,
                                speed=args.speed, pitch_shift=args.pitch_offset, pitch_range=args.pitch_span,
                                focus_strength=args.focus_strength, auto_focus=not args.no_auto_focus)
    except UnreadableText:
        print("Nothing to read: only Belarusian text can be read aloud. No file was written.", file=sys.stderr)
        return 1
    audio = limit_peak(raw, PEAK)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    soundfile.write(str(output), audio, model.config.sampling_rate_hz, subtype="FLOAT")

    for utterance in utterances:
        print(" ".join(utterance.symbols))
    peak = float(np.abs(raw).max()) if len(raw) else 0.0
    count = len(utterances)
    print(f"{len(audio) / model.config.sampling_rate_hz:.2f} s, {count} utterance{'' if count == 1 else 's'}, "
          f"peak {peak:.4f}" + (f", scaled down to {PEAK}" if peak > PEAK else ""))
    return 0


def _dub(args, parser):
    import soundfile
    from .belg2p_backend import normalize_text
    from .checkpoint import load_checkpoint
    from .dub import dub, read_reference
    from .dub_phrases import dub_phrases, split_phrases
    from .speak import add_final_mark, limit_peak
    from .text import phonemize

    model = load_checkpoint(args.checkpoint, args.device)
    voices = model.config.voice_names
    voice = voices[0] if args.voice is None else args.voice
    if voice not in voices:
        parser.error(f"unknown voice {voice!r}; available: {', '.join(voices)}")
    vocoder = load_checkpoint(args.vocoder, args.device) if args.vocoder else None
    text = args.text if args.text is not None else Path(args.text_file).read_text(encoding="utf-8")
    text = normalize_text(text)
    try:
        spoken = [phonemize(phrase, normalize=False, split_long=True) for phrase in (split_phrases(text) if args.phrases else [add_final_mark(text)])]
        rate = model.config.sampling_rate_hz
        reference = read_reference(args.reference, rate, args.start, args.end)
        if args.phrases:
            result = dub_phrases(model, spoken, voice, reference, vocoder, args.pitch_offset, args.seed)
        else:
            result = dub(model, spoken[0], voice, reference, vocoder, pitch_shift=args.pitch_offset,
                         pitch_range=args.pitch_span, loudness=args.loudness, seed=args.seed)
    except ValueError as error:
        print(f"{error}. No file was written.", file=sys.stderr)
        return 1
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    soundfile.write(str(output), limit_peak(result.samples), rate, subtype="FLOAT")
    for phonemes in spoken:
        print(" ".join(phonemes.symbols))
    print(f"{len(result.samples) / rate:.2f} s, voice {voice}")
    if args.phrases:
        for phrase in result.phrases:
            print(f"{phrase.start:.2f}-{phrase.stop:.2f} s: spoken in {phrase.spoken:.2f} s, tempo {phrase.tempo:.2f}, "
                  f"pitch {phrase.register:+.1f} st, span x{phrase.span:.2f}, loudness {phrase.loudness:+.1f} dB"
                  + (", TOO LONG for its place" if phrase.crowded else ""))
        if result.unsure:
            print("Warning: the pauses of the reference do not clearly make so many phrases; check the times above.",
                  file=sys.stderr)
    elif result.doubtful:
        print("Warning: the text fits the reference badly; check that it is exactly what is said there.", file=sys.stderr)
    return 0


def _export_onnx(args, parser):
    from .checkpoint import load_checkpoint
    from .export import export_onnx, write_json

    model = load_checkpoint(args.checkpoint)
    output = Path(args.output)
    record = export_onnx(model, output, args.opset, args.noise_input)
    write_json(output.with_suffix(".json"), record)
    for path in (output, output.with_suffix(".json")):
        print(f"{path.stat().st_size:>12,}  {path}")
    return 0


def _export_web(args, parser):
    from .web import export_web

    export_web(args.checkpoint, args.output, args.rebuild_stress, args.stress_corpus, args.opset)
    return 0


def _subset_voices(args, parser):
    import torch
    from .checkpoint import read_container, subset_voices

    voices = [name for item in args.voices for name in item.split(",") if name]
    torch.save(subset_voices(read_container(args.source), voices), args.result)
    print(f"{args.result}: {' '.join(voices)}")
    return 0


def _prepare(args, parser):
    from .prepare import main as run

    return run(args)


def _annotate(args, parser):
    from .annotate import main as run

    return run(args)


def _parameters(args, parser):
    from .report import main as run

    return run(args)


def _evaluate(args, parser):
    from .evaluate import main as run

    return run(args)


def _train(args, parser):
    from .trainer import check_arguments, main as run

    check_arguments(args, parser)
    return run(args)


def _container(args, parser):
    from .trainer import inference_container, read_training_checkpoint, save_atomically

    container = inference_container(read_training_checkpoint(args.checkpoint))
    save_atomically(container, args.output)
    print(f"{args.output}: step {container['step']}, {len(container['model'])} tensors")
    return 0


def _add_training_commands(commands):
    from .trainer import add_arguments

    train = commands.add_parser("train", help="train the acoustic model on annotated recordings")
    add_arguments(train)
    train.set_defaults(run=_train, parser=train)

    container = commands.add_parser("container", help="make the inference container of a training checkpoint")
    container.add_argument("--checkpoint", required=True, help="a training checkpoint (last.pt, step-*.pt)")
    container.add_argument("--output", required=True)
    container.set_defaults(run=_container, parser=container)


def _add_data_commands(commands):
    splits = ("train", "validation", "test")

    prepare = commands.add_parser("prepare", help="compute the acoustic features of one split of recordings")
    prepare.add_argument("--inputs", nargs="+", required=True, help=".jsonl or .parquet files with the rows")
    prepare.add_argument("--output", required=True, help="feature directory")
    prepare.add_argument("--split", required=True, choices=splits)
    prepare.add_argument("--transcript-column", default="text")
    prepare.add_argument("--voice-column", default="voice_id")
    prepare.add_argument("--config", help="configuration file (JSON)")
    prepare.add_argument("--resume", action="store_true", help="continue a preparation of the same inputs")
    prepare.add_argument("--workers", type=int, default=1)
    prepare.set_defaults(run=_prepare, parser=prepare)

    annotate = commands.add_parser("annotate", help="align symbols to frames and select the rows to train on")
    annotate.add_argument("--features", required=True, help="feature directory (only read)")
    annotate.add_argument("--output", required=True, help="annotation directory")
    annotate.add_argument("--source-revision", required=True, help="free label of the data")
    annotate.add_argument("--config", help="configuration file (JSON)")
    annotate.add_argument("--device", default="cuda")
    annotate.add_argument("--splits", nargs="+", choices=splits, default=list(splits))
    annotate.add_argument("--limit", type=int, help="trial run on the leading rows of every split")
    annotate.add_argument("--resume", action="store_true",
                          help="continue, or apply other limits to the alignments already made")
    annotate.add_argument("--retime", type=int, default=0, help="refinement passes")
    annotate.add_argument("--retime-band", type=int, default=4, help="frames a boundary may move in refinement")
    annotate.add_argument("--stage", default="ctc", help="whose frame counts to keep: ctc or refined-<pass>")
    annotate.add_argument("--shortest-pause-frames", type=int, default=7)
    annotate.add_argument("--weak-sound-share-limit", type=float, default=0.25)
    annotate.add_argument("--lowest-symbol-probability", type=float, default=0.5)
    annotate.add_argument("--longest-sound-frames", type=int, default=70)
    annotate.add_argument("--lowest-vowel-voicing", type=float, default=0.5)
    annotate.add_argument("--slowest-sounds-per-second", type=float, default=4.0)
    annotate.add_argument("--fastest-sounds-per-second", type=float, default=30.0)
    annotate.set_defaults(run=_annotate, parser=annotate)

    parameters = commands.add_parser("parameters", help="count the values of a freshly built model")
    parameters.add_argument("--config", help="configuration file (JSON)")
    parameters.set_defaults(run=_parameters, parser=parameters)

    evaluate = commands.add_parser("evaluate", help="speak dataset and new sentences and compare with the recordings")
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--annotations", required=True, help="annotation directory")
    evaluate.add_argument("--output", required=True, help="directory for report.json and audio/")
    evaluate.add_argument("--label", required=True, help="free label, copied into the report")
    evaluate.add_argument("--splits", nargs="+", choices=splits, default=list(splits))
    evaluate.add_argument("--train-selection", type=int,
                          help="take train examples from the trainer's balanced selection of this size")
    evaluate.add_argument("--rows-per-voice", type=int, default=4, help="examples per voice and split")
    evaluate.add_argument("--voices", nargs="+", help="default: all voices of the checkpoint")
    evaluate.add_argument("--new-sentences", type=int, default=8, help="how many of the fixed new sentences")
    evaluate.add_argument("--device", default="cuda")
    evaluate.add_argument("--recogniser-model", default="large-v3-turbo")
    evaluate.add_argument("--recogniser-device", default="cuda", help="device of the recogniser, optionally name:index")
    evaluate.add_argument("--no-recogniser", action="store_true", help="skip transcription and word error rates")
    evaluate.add_argument("--seed", type=int, default=0)
    evaluate.add_argument("--speed", type=float, default=1.0)
    evaluate.add_argument("--pitch-span", type=float, default=1.0)
    evaluate.set_defaults(run=_evaluate, parser=evaluate)


def build_parser():
    parser = argparse.ArgumentParser(description="Belarusian text-to-speech (liltts-be).")
    commands = parser.add_subparsers(dest="command", required=True)

    speak = commands.add_parser("speak", help="read a text aloud into a sound file")
    speak.add_argument("--checkpoint", required=True)
    source = speak.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--text-file", help="a UTF-8 text file")
    speak.add_argument("--output", required=True, help="sound file; the extension chooses the container")
    speak.add_argument("--voice", help="default: the first voice of the checkpoint")
    speak.add_argument("--list-voices", action="store_true", help="print the voices and exit")
    speak.add_argument("--style", help="style name or weighted mix such as 'angry:0.9,whispers:0.9'")
    speak.add_argument("--style-strength", type=float, default=STYLE_STRENGTH)
    speak.add_argument("--focus-strength", type=float, default=None,
                       help="strength of logical stress, 0 to 3 (default: 1.0)")
    speak.add_argument("--no-auto-focus", action="store_true",
                       help="logical stress only where the text has *word* markup, never chosen by the model")
    speak.add_argument("--speed", type=float, default=1.0,
                       help="larger is faster; [speed=0.8]words[/speed] in the text changes it for those words")
    speak.add_argument("--pitch-offset", type=float, default=0.0, help="in natural-log units, 0.0578 per semitone")
    speak.add_argument("--pitch-span", type=float, default=1.0)
    speak.add_argument("--device", default="cpu")
    speak.add_argument("--no-auto-stress", action="store_true", help="keep only the stress marks of the text")
    speak.add_argument("--frontend", help=f"text front end; the only one is {FRONTEND_NAME}")
    speak.add_argument("--accept-other-frontend", action="store_true")
    speak.set_defaults(run=_speak, parser=speak)

    dub = commands.add_parser("dub", help="read a text with the timing, melody and loudness of a recording of it")
    dub.add_argument("--checkpoint", required=True, help="a source-filter checkpoint (checkpoints/acoustic/inference.pt)")
    dub.add_argument("--vocoder", help="a neural checkpoint whose wave stage renders the result (checkpoints/inference.pt)")
    dub.add_argument("--reference", required=True, help="sound file with the same words, one speaker, without music")
    source = dub.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="exactly what is said in the reference (with --phrases: its translation)")
    source.add_argument("--text-file", help="a UTF-8 text file")
    dub.add_argument("--phrases", action="store_true",
                     help="the text is a translation: a line for every phrase of the reference, divided by its pauses "
                          "(--pitch-span and --loudness are not used)")
    dub.add_argument("--output", required=True, help="sound file, as long as the stretch of the reference")
    dub.add_argument("--start", type=float, default=0.0, help="seconds; where the stretch of the reference begins")
    dub.add_argument("--end", type=float, help="seconds; where it ends (default: the end of the file)")
    dub.add_argument("--voice", help="default: the first voice of the checkpoint")
    dub.add_argument("--pitch-offset", type=float, default=0.0, help="in natural-log units, 0.0578 per semitone")
    dub.add_argument("--pitch-span", type=float, default=1.0, help="1 keeps the melody of the reference as it is")
    dub.add_argument("--loudness", type=float, default=1.0, help="0: the model's own loudness, 1: the reference's")
    dub.add_argument("--seed", type=int, default=0)
    dub.add_argument("--device", default="cpu")
    dub.set_defaults(run=_dub, parser=dub)

    onnx = commands.add_parser("export-onnx", help="write the graph of one utterance and its metadata")
    onnx.add_argument("--checkpoint", required=True)
    onnx.add_argument("--output", required=True)
    onnx.add_argument("--opset", type=int, default=DEFAULT_OPSET)
    onnx.add_argument("--noise-input", action="store_true",
                      help="source-filter models only: take the noise from a further input")
    onnx.set_defaults(run=_export_onnx, parser=onnx)

    web = commands.add_parser("export-web", help="fill a directory with the files of the browser client")
    web.add_argument("--checkpoint", required=True)
    web.add_argument("--output", required=True, help="directory")
    web.add_argument("--rebuild-stress", action="store_true")
    web.add_argument("--stress-corpus", nargs="*", default=[], help="JSON-lines files with stress-marked texts")
    web.add_argument("--opset", type=int, default=DEFAULT_OPSET)
    web.set_defaults(run=_export_web, parser=web)

    subset = commands.add_parser("subset-voices", help="copy a checkpoint keeping only some voices")
    subset.add_argument("source")
    subset.add_argument("result")
    subset.add_argument("--voices", nargs="+", required=True)
    subset.set_defaults(run=_subset_voices, parser=subset)
    _add_data_commands(commands)
    _add_training_commands(commands)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.run(args, args.parser)


if __name__ == "__main__":
    sys.exit(main())
