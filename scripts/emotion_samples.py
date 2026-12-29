"""One sentence in every style of a model, for listening.

    python scripts/emotion_samples.py inference.pt OUT --voices pl-pl-tutor-5 uk-ua-advisor-2

The other voices speak it without a tag only: this shows whether they still sound as before the emotion training.
"""

import argparse
from pathlib import Path

import soundfile as sf

from liltts.checkpoint import load_checkpoint
from liltts.speak import STYLE_STRENGTH, speak

TEXT = "Заўтра мы паедзем у вёску да бабулі, і ты паедзеш разам з намі."


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--voices", nargs="+", required=True)
    parser.add_argument("--text", default=TEXT)
    parser.add_argument("--strength", type=float, default=STYLE_STRENGTH, help="of the styles: 0 to 4, up to 2 in training")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    model = load_checkpoint(args.checkpoint, args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    count = 0
    for voice in model.config.voice_names:
        for style in (None,) + (tuple(model.config.style_names) if voice in args.voices else ()):
            wave, _ = speak(model, args.text, voice, style=style, style_strength=args.strength)
            sf.write(args.output / f"{voice}_{style or 'neutral'}.wav", wave, model.config.sampling_rate_hz)
            count += 1
    print(f"{count} samples -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
