use be_phonemizer::{
    dictionary::Dictionary,
    engine::Engine,
    frontend::{Frontend, Phonemes, MARK},
    tokens::symbols,
};
use std::sync::OnceLock;

fn frontend() -> &'static Frontend {
    static F: OnceLock<Frontend> = OnceLock::new();
    F.get_or_init(|| Frontend::new().unwrap())
}
fn focused(text: &str) -> String {
    let p = frontend().phonemize(text, true).unwrap();
    let focus = p.focus.unwrap_or_default();
    joined(
        &p.tokens
            .ids
            .iter()
            .zip(focus)
            .filter(|x| x.1 == 1)
            .map(|x| *x.0)
            .collect::<Vec<_>>(),
    )
}
fn joined(ids: &[usize]) -> String {
    ids.iter().map(|&i| symbols()[i]).collect()
}
fn plain(text: &str) -> Phonemes {
    frontend().phonemize(text, false).unwrap()
}

/// Every fifth line of the comparison with Java BelG2P (see README for the full run).
#[test]
fn strict_engine_equals_java() {
    let dictionary =
        Dictionary::from_compact(&include_bytes!("../data/dictionary.fst")[..]).unwrap();
    let engine = Engine::strict_upstream(dictionary).unwrap();
    for row in include_str!("data/java_words.tsv").lines() {
        let (input, expected) = row.split_once('\t').unwrap();
        let words: Vec<_> = input.split_whitespace().collect();
        assert_eq!(engine.words(&words).unwrap(), expected, "{input}");
    }
    for row in include_str!("data/java_sentences.tsv").lines() {
        let (input, expected) = row.split_once('\t').unwrap();
        assert_eq!(engine.text(input).unwrap(), expected, "{input}");
    }
}

#[test]
fn stress_sources() {
    let f = frontend();
    // Dictionary, function words, a mark in the text, initial "ў", an unknown word, hyphens.
    assert_eq!(f.stressed("Не ведаю, што гэта."), "Не ве́даю, што гэ́та.");
    assert_eq!(f.stressed("мука́ му́ка"), "мука́ му́ка");
    assert_eq!(f.stressed("ва ўвазе ўжо"), "ва ўва́зе ўжо́");
    assert_eq!(f.stressed("цяжкая-цяжкая"), "цяжка́я-цяжка́я");
    assert_eq!(f.stressed("двухдумства").matches('\u{301}').count(), 1);
}

#[test]
fn user_words_win() {
    let mut f = Frontend::new().unwrap();
    f.stress_mut().add_word("О'Бра́ен").unwrap();
    f.stress_mut().add_word("гэта").unwrap();
    assert_eq!(
        f.stressed("О’Браен і гэта"),
        "Оʼбра́ен і гэта".replace("бра", "Бра")
    );
    assert!(f.stress_mut().add_word("сл\u{301}ова").is_err());
    assert!(f.stress_mut().add_word("word").is_err());
}

#[test]
fn spelling_variants_sound_the_same() {
    let expected = plain("абʼём").tokens.ids;
    for text in ["аб'ём", "аб’ём", "аб`ём", "аб'е\u{308}м", "аб\u{ad}'ём"] {
        assert_eq!(plain(text).tokens.ids, expected, "{text}");
    }
    assert_eq!(plain("'так'").tokens.ids, plain("‘так’").tokens.ids);
    assert_eq!(joined(&plain("'так'").tokens.ids), "<bos>'tak'<eos>");
}

#[test]
fn capitals_do_not_change_pronunciation() {
    for word in ["адзін", "адна", "еўразія", "неабходна"] {
        let upper = word[..2].to_uppercase() + &word[2..];
        assert_eq!(plain(word).tokens.ids, plain(&upper).tokens.ids, "{word}");
        assert_eq!(
            plain(word).tokens.ids,
            plain(&word.to_uppercase()).tokens.ids,
            "{word}"
        );
    }
}

#[test]
fn focus_follows_the_word_through_a_merged_boundary() {
    assert_eq!(focused("Трэба *расчыніць* дзверы хутка."), "raʂt͡ʂɨnʲid͡zʲː");
    assert_eq!(focused("Трэба расчыніць *дзверы* хутка."), "d͡zʲːvʲɛrɨ");
    assert_eq!(focused("Трэба расчыніць дзверы *хутка*."), "xutka");
    assert_eq!(
        focused("Трэба *расчыніць дзверы* хутка."),
        "raʂt͡ʂɨnʲid͡zʲːvʲɛrɨ"
    );
    assert_eq!(focused("*Па-беларуску* так"), "pabʲɛɫarusku");
    assert!(frontend()
        .phonemize("так 2 * 2", true)
        .unwrap()
        .focus
        .is_none());
}

#[test]
fn marks_point_at_the_next_word() {
    let bare = plain("Трэба расчыніць дзверы хутка.");
    let marked = plain(&format!(
        "{MARK}Трэба расчыніць {MARK}дзверы ху{MARK}тка.{MARK}"
    ));
    assert_eq!(bare.tokens.ids, marked.tokens.ids);
    let at = |i: usize| symbols()[marked.tokens.ids[marked.marks[i]]];
    assert_eq!(marked.marks[0], 1);
    assert_eq!(at(1), "d͡zʲː");
    assert_eq!((at(2), at(3)), ("<eos>", "<eos>"));
}

#[test]
fn any_text_is_accepted() {
    for text in [
        "",
        " ",
        "...",
        "\u{301}",
        "б\u{301}а\u{301}\u{301}",
        "ь",
        "ʼ",
        "-",
        "а-",
        "|",
        "а|б",
        "🙂",
        "hello мір 5°",
        "*",
        "**",
        "а*б",
        "ЎЎЎ",
        "дж-з",
        "\u{1c}",
    ] {
        let p = frontend().phonemize(text, true).unwrap();
        assert_eq!(p.tokens.ids.len(), p.tokens.stress.len());
    }
}

#[test]
fn text_that_needs_normalization() {
    let f = frontend();
    // The sentences of BelVoice's own test.
    for text in [
        "Сёння выдатнае надвор’е: мы (я і ты) пойдзем у па́рк!",
        "Гэ́та кампʼю́тар, а вось — п’е́са пра в’етна́мцаў…",
        "Ён сказа́ў: «Прывіта́нне, до́м мо́й!» — і за́раз жа сышо́ў.",
        "Адзі́н, два́, тры́ — [па́ўза] — пачалі́!",
        "НАВІНЫ ДНЯ",
        "\u{feff}Мо\u{ad}й мои\u{306} сто\u{2011}сто", // invisible characters, "й" in two characters
        "",
    ] {
        assert_eq!(f.needs_normalization(text), None, "{text}");
    }
    for (text, reason, piece) in [
        ("У 2027 го́дзе ўсё́ будзе іна́кш.", "character", "2"),
        ("Зні́жка 50% на ўсе тава́ры!", "character", "5"),
        ("Ко́шт / су́ма: № пяць.", "character", "/"),
        ("Мы наве́далі БДУ́ і АА́Н.", "acronym", "БДУ"),
        ("А́драс — ву́л. Яку́ба Ко́ласа.", "abbreviation", "вул."),
        ("Гэ́та аб’я́ва БелТА́.", "mixed_case", "лТ"),
        ("Гл. далей.", "abbreviation", "Гл."),
        ("Гэта, г.зн. тое.", "abbreviation", "г.з"),
        ("Пяць кг бульбы", "no_vowels", "кг"),
        ("Что ищет", "russian_letter", "и"),
    ] {
        let (got, shown) = f.needs_normalization(text).expect(text);
        assert_eq!((got.name(), shown.as_str()), (reason, piece), "{text}");
    }
}
