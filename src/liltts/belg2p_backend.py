"""Belarusian front end in Rust (``rust/``): BelVoice stress, BelG2P rules, TTS symbols."""

from functools import lru_cache
from pathlib import Path

try:
    import be_phonemizer
except ImportError as error:
    raise ImportError("the Rust front end is not installed: run `pip install ./rust` in the project folder "
                      "(needs Rust), or install a ready wheel from wheels/") from error

STRESS_WORDS = Path(__file__).with_name("be_stress.txt")
MARK = be_phonemizer.MARK


def read_stress_words(path=STRESS_WORDS):
    """Words with marked stress, one per line; ``#`` starts a comment."""
    lines = (line.partition("#")[0].strip() for line in Path(path).read_text(encoding="utf-8").splitlines())
    return [line for line in lines if line]


@lru_cache(maxsize=1)
def frontend():
    """The shared front end. It is thread-safe."""
    return be_phonemizer.Frontend(read_stress_words())


def text_to_belg2p_ipa(text: str, normalize: bool = True) -> str:
    """Belarusian text to IPA in the notation of BelG2P; words without marked stress get it automatically."""
    return frontend().ipa(text, normalize=normalize)


def normalize_text(text: str) -> str:
    """Numbers, dates, units, abbreviations and foreign words written out as they are read.

    ``*word*`` and ``[speed=0.8]...[/speed]`` stay around the same words, lines stay lines. For texts to be
    spoken; a transcript of a recording must say what the speaker said, see ``needs_normalization``.
    """
    return frontend().normalize(text)


def needs_normalization(text: str):
    """Why a text cannot be read as it is written: ``(reason, piece of the text)``, or ``None`` when it can.

    Finds numbers, Latin letters, special characters, abbreviations and acronyms (the check of BelVoice).
    """
    return frontend().needs_normalization(text)
