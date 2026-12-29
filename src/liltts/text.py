"""Belarusian text -> symbol ids and stress ids via the Rust BelG2P front end."""

import hashlib
import json
from dataclasses import dataclass, field

from .be_ipa_map import (
    BE_CONSONANTS,
    BE_PHONES,
    BE_PHONE_SET,
    BE_SYMBOLS,
    BE_SYMBOL_TO_ID,
    BE_VOICELESS,
    BE_VOWELS,
    BE_VOWEL_SET,
    BOS,
    EOS,
    PAD,
    PUNCTUATION,
    SP,
    SPECIALS,
    UNK,
)
from .belg2p_backend import MARK, frontend

START, END, GAP, UNKNOWN = BOS, EOS, SP, UNK
# The order is frozen and matches SmallBE_TTS_Advanced/tiny-voca-it (106 symbols).
SYMBOLS = BE_SYMBOLS
SYMBOL_ID = BE_SYMBOL_TO_ID

CONSONANTS = BE_CONSONANTS
VOWELS = BE_VOWELS
VOICELESS = BE_VOICELESS
FRICATIVES = frozenset({"f", "fʲ", "s", "sʲ", "ʂ", "x", "xʲ", "fː", "fʲː", "sː", "sʲː", "ʂː", "xː"})

SOUNDING_IDS = frozenset(SYMBOL_ID[s] for s in (UNKNOWN,) + tuple(BE_PHONES))
VOWEL_IDS = frozenset(SYMBOL_ID[s] for s in BE_VOWELS)
CLOSING_IDS = frozenset(SYMBOL_ID[s] for s in (".", "?", "!", "…"))

FRONTEND_NAME = "belg2p"
FRONTEND_IDENTITY = {
    "frontend_version": "be-belg2p-2",
    "language": "be",
    "phonemizer": "belg2p",
    "symbols": list(SYMBOLS),
}
AUTO_STRESS_VARIABLE = "LILTTS_AUTO_STRESS"
# Long consonants that the acoustic model draws out; synthesis gives it two short ones: "t t" in "фрагмент тэксту".
SPLIT_LONG = {SYMBOL_ID[c + "ː"]: SYMBOL_ID[c] for c in ("t",)}


class UnreadableText(ValueError):
    """The text has no pronounceable Belarusian phonemes."""


def frontend_fingerprint(identity=None):
    record = json.dumps(FRONTEND_IDENTITY if identity is None else identity, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(record.encode("utf-8")).hexdigest()


def select_frontend(name):
    if name != FRONTEND_NAME:
        raise ValueError(f"unknown front end {name!r}; the only one is {FRONTEND_NAME!r}")
    return name


@dataclass
class Phonemes:
    symbols: list = field(default_factory=list)
    ids: list = field(default_factory=list)
    stress: list = field(default_factory=list)
    unknown: list = field(default_factory=list)
    marks: list = field(default_factory=list)

    def __len__(self):
        return len(self.ids)


def sentence_words(ids):
    """Sentences of a symbol sequence, each a list of word spans as (first, stop)."""
    sentences, words, start = [], [], None
    for position, symbol in enumerate(list(ids) + [None]):
        if symbol in SOUNDING_IDS:
            start = position if start is None else start
            continue
        if start is not None:
            words.append((start, position))
            start = None
        if words and (symbol is None or symbol in CLOSING_IDS):
            sentences.append(words)
            words = []
    return sentences


def split_long_consonants(phones, focus=None):
    """Write the long consonants of ``SPLIT_LONG`` as two short ones; returns ``(Phonemes, focus)``."""
    source = [i for i, symbol in enumerate(phones.ids) for _ in range(1 + (symbol in SPLIT_LONG))]
    ids = [SPLIT_LONG.get(phones.ids[i], phones.ids[i]) for i in source]
    split = Phonemes(
        symbols=[SYMBOLS[i] for i in ids],
        ids=ids,
        stress=[phones.stress[i] for i in source],
        unknown=phones.unknown,
        # A word that begins with a shared consonant begins with the second half of it.
        marks=[source.index(at) + (phones.ids[at] in SPLIT_LONG) for at in phones.marks],
    )
    return split, (None if focus is None else [focus[i] for i in source])


def _phonemize(text, focus, normalize, split_long):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("the text must be a non-empty string")
    spoken = frontend().phonemize(text, focus=focus, normalize=normalize)
    if not SOUNDING_IDS.intersection(spoken.ids):
        raise UnreadableText("there is nothing to pronounce in this text")
    phones = Phonemes(
        symbols=[SYMBOLS[i] for i in spoken.ids],
        ids=list(spoken.ids),
        stress=list(spoken.stress),
        unknown=list(spoken.unknown),
        marks=list(spoken.marks),
    )
    flags = None if spoken.focus is None else list(spoken.focus)
    return split_long_consonants(phones, flags) if split_long else (phones, flags)


def phonemize(text, auto_stress=None, normalize=True, split_long=False):
    """Convert Belarusian text to ``Phonemes``.

    Words with a stress mark (U+0301) keep it, all others get their stress automatically.
    Numbers, abbreviations and foreign words are read in words; ``normalize=False`` takes the text as it is
    written, for transcripts, which must say what the speaker said.
    ``split_long`` is for synthesis, see ``split_long_consonants``; the training data keep "tː".
    ``Phonemes.marks`` holds, for every ``MARK`` in the text, the symbol where the next word begins.
    """
    del auto_stress  # BelG2P needs lexical stress, so it is always filled in.
    return _phonemize(text, False, normalize, split_long)[0]


def phonemize_with_focus(text, auto_stress=None, normalize=True, split_long=False):
    """Phonemise Belarusian text that may contain ``*word*`` logical-stress markup.

    Returns ``(Phonemes, focus)`` where ``focus`` is ``None`` when no ``*...*`` markers appear,
    or a list of ``0/1`` flags aligned 1-to-1 with ``Phonemes.ids`` marking every symbol of the
    starred words. A long consonant shared by two words belongs to both.
    """
    del auto_stress
    return _phonemize(text, True, normalize, split_long)
