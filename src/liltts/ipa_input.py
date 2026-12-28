"""Phonemes written by the user, in IPA, instead of text.

The notation is the one of BelG2P and of ``to_ipa``: ``ˈ`` before the stressed syllable or right before its vowel,
spaces between words, punctuation as in text, ``*word*`` for logical stress.
"""

import re

from .be_ipa_map import phonemize_from_belg2p_ipa
from .text import BOS, END, GAP, SOUNDING_IDS, START, SYMBOL_ID, VOWELS, Phonemes, UnreadableText

_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+|(?<=[.!?…][\"')»”*])\s+|\s*\n\s*")
_CLOSED = re.compile(r"[.!?…,;:][\"')»”*]*$")


class UnknownPhonemes(ValueError):
    """The input has characters that are not phonemes of the model."""

    def __init__(self, characters):
        self.characters = list(dict.fromkeys(characters))
        super().__init__("not phonemes of the model: " + " ".join(self.characters))


def _joined(text):
    """``<bos> d ɔ b r ɨ <sp> …``, symbols apart with ``<sp>`` between words, as ordinary IPA."""
    lines = []
    for line in text.splitlines():
        if GAP in line or BOS in line:
            line = "".join(line.split()).replace(GAP, " ").replace(START, "").replace(END, "")
            line = re.sub(r"([,.?!;:…—])(?=[^\s,.?!;:…—\"')])", r"\1 ", line)
        lines.append(line)
    return "\n".join(lines)


def split_ipa(text):
    """Sentences of phonemes, one utterance each. The last one is closed with a full stop."""
    sentences = [part.strip() for part in _SENTENCE_END.split(_joined(text)) if part and part.strip()]
    return [part if _CLOSED.search(part) else part + "." for part in sentences]


def read_ipa(text):
    """One utterance of IPA -> ``(Phonemes, focus)``, the same as ``phonemize_with_focus`` gives for text."""
    symbols, stress, focus, unknown = [START], [0], [0], []
    parts, space = text.split("*"), ""
    if len(parts) % 2 == 0:
        raise ValueError("a * without a pair")
    for number, part in enumerate(parts):
        part, space = space + part.rstrip(), part[len(part.rstrip()):]
        if not part.strip():
            space = part + space
            continue
        # The leading vowel lets a part of punctuation alone be read; it is dropped from the result.
        # BelG2P writes ʋ for the symbol v.
        read = phonemize_from_belg2p_ipa("a" + part.replace("v", "ʋ"))
        unknown += read.unknown
        new, marks = list(read.symbols[1:-1])[1:], list(read.stress[1:-1])[1:]
        if new and new[0] == GAP and SYMBOL_ID[symbols[-1]] not in SOUNDING_IDS:
            new, marks = new[1:], marks[1:]
        symbols += new
        stress += marks
        focus += [int(number % 2 == 1 and SYMBOL_ID[s] in SOUNDING_IDS) for s in new]
    if unknown:
        raise UnknownPhonemes(unknown)
    ids = [SYMBOL_ID[s] for s in symbols + [END]]
    if not SOUNDING_IDS.intersection(ids):
        raise UnreadableText("there are no phonemes to pronounce")
    return Phonemes(symbols + [END], ids, stress + [0]), (focus + [0] if len(parts) > 1 else None)


def to_ipa(phonemes):
    """``Phonemes`` as IPA with stress, which ``read_ipa`` reads back to the same symbols."""
    out = []
    for symbol, stress in zip(phonemes.symbols, phonemes.stress):
        if symbol in (START, END):
            continue
        if symbol == GAP:
            out.append(" ")
            continue
        if out and out[-1][-1] in ",.?!;:…—" and symbol not in ',.?!;:…")':
            out.append(" ")
        elif symbol == "—" and out:
            out.append(" ")
        out.append({1: "ˈ", 2: "ˌ"}.get(stress, "") + symbol if symbol in VOWELS else symbol)
    return "".join(out).strip()
