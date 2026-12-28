import pytest

from liltts.ipa_input import UnknownPhonemes, read_ipa, split_ipa, to_ipa
from liltts.belg2p_backend import text_to_belg2p_ipa
from liltts.text import UnreadableText, phonemize, phonemize_with_focus

TEXTS = [
    "Добры дзень! Як вашы справы?",
    "Я купіла насенне, а «ён» — не.",
    "Усе людзі нараджаюцца свабоднымі і роўнымі ў сваёй годнасці і правах.",
    "Ганна (сястра) сказала: «Не!»",
    "Дзьмухавец, джала; цвік… гузік.",
]


@pytest.mark.parametrize("text", TEXTS)
def test_shown_phonemes_are_read_back_the_same(text):
    spoken = phonemize(text)
    read, focus = read_ipa(to_ipa(spoken))
    assert (read.ids, read.stress, focus) == (spoken.ids, spoken.stress, None)


@pytest.mark.parametrize("text", TEXTS + ["Я *ўчора* купіла машыну.", "Я купіла *новую машыну*, *а* ён — не."])
def test_ipa_of_belg2p_gives_what_the_text_gives(text):
    spoken, wanted = phonemize_with_focus(text)
    read, focus = read_ipa(text_to_belg2p_ipa(text))
    assert (read.ids, read.stress, focus) == (spoken.ids, spoken.stress, wanted)


def test_symbols_apart_are_read_too():
    spoken = phonemize(TEXTS[0])
    [first, second] = split_ipa(" ".join(spoken.symbols))
    assert read_ipa(first)[0].ids[1:-1] + read_ipa(second)[0].ids[1:-1] == spoken.ids[1:-1]


def test_sentences_and_the_final_mark():
    assert split_ipa("dˈɔm. kˈɔt!\nlʲˈɛs") == ["dˈɔm.", "kˈɔt!", "lʲˈɛs."]


def test_mistakes_are_named():
    with pytest.raises(UnknownPhonemes) as error:
        read_ipa("dˈɔm жq")
    assert error.value.characters == ["ж", "q"]
    with pytest.raises(UnreadableText):
        read_ipa("...")
    with pytest.raises(ValueError):
        read_ipa("*dˈɔm")
