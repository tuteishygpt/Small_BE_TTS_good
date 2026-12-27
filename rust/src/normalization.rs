//! Finds text that has to be written out in words before it can be read: numbers, abbreviations...
//!
//! Port of `NormalizationLLM.needs_text_normalization` from <https://github.com/Belarus/BelVoice>.
use regex::Regex;
use std::sync::LazyLock;

/// Why a text needs normalization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Reason {
    /// A digit, a Latin letter, `%`, `№`... Anything but Belarusian letters and punctuation.
    Character,
    /// и, щ, ъ
    RussianLetter,
    /// "ЗША" in a text that is not all in capitals
    Acronym,
    /// "г.зн.", "гл. далей", "вул."
    Abbreviation,
    /// "БелТА"
    MixedCase,
    /// "млн", "кг"
    NoVowels,
}

impl Reason {
    pub fn name(self) -> &'static str {
        match self {
            Self::Character => "character",
            Self::RussianLetter => "russian_letter",
            Self::Acronym => "acronym",
            Self::Abbreviation => "abbreviation",
            Self::MixedCase => "mixed_case",
            Self::NoVowels => "no_vowels",
        }
    }
}

fn regex(pattern: &str) -> Regex {
    Regex::new(pattern).expect("the pattern is valid")
}

static DISALLOWED: LazyLock<Regex> = LazyLock::new(|| {
    regex(r#"[^а-яёіўА-ЯЁІЎ\sʼ'’\x{301}´.,?!:;…"«»„“”‚‘()\[\]{}\-\x{2010}\x{2012}-\x{2015}]"#)
});
/// Tried in this order on a text without stress marks; the first group is the piece to show.
static REST: LazyLock<[(Reason, Regex); 6]> = LazyLock::new(|| {
    [
        (Reason::RussianLetter, regex("([ищъИЩЪ])")),
        (Reason::Acronym, regex(r"\b([А-ЯЁІЎ]{2,})\b")),
        (Reason::Abbreviation, regex(r"([а-яёіў]\.[а-яёіў])")),
        (
            Reason::Abbreviation,
            regex(r"\b([а-яёіўА-ЯЁІЎ]{1,4}\.)\s+[а-яёіў]"),
        ),
        (
            Reason::Abbreviation,
            regex(r"(?i)\b((?:вул|вобл|напр|гадз|праф|акад|тав|руб|кап|аг|сял|тыс)\.)(?:\s|$)"),
        ),
        (Reason::MixedCase, regex("([а-яёіў][А-ЯЁІЎ])")),
    ]
});
static WORD: LazyLock<Regex> = LazyLock::new(|| regex("[а-яёіўА-ЯЁІЎ']+"));

fn is_upper(text: &str) -> bool {
    !text.contains(char::is_lowercase) && text.contains(char::is_uppercase)
}

/// The first reason why the text cannot be read as it is, with the piece of text that shows it.
/// Letters must be composed (NFC).
pub fn needs_normalization(text: &str) -> Option<(Reason, String)> {
    if let Some(m) = DISALLOWED.find(text) {
        return Some((Reason::Character, m.as_str().into()));
    }
    let clean: String = text
        .chars()
        .filter(|c| !matches!(c, '\u{301}' | '´'))
        .map(|c| if matches!(c, 'ʼ' | '’') { '\'' } else { c })
        .collect();
    let title = is_upper(&clean);
    for (reason, pattern) in REST.iter() {
        if *reason == Reason::Acronym && title {
            continue;
        }
        if let Some(found) = pattern.captures(&clean) {
            return Some((*reason, found[1].into()));
        }
    }
    WORD.find_iter(&clean)
        .map(|m| m.as_str().trim_matches('\''))
        .find(|word| {
            let lower = word.to_lowercase();
            !word.is_empty()
                && !lower.contains(|c| "аеёіоуыэюя".contains(c))
                && !["з", "ў", "б", "ж"].contains(&lower.as_str())
        })
        .map(|word| (Reason::NoVowels, word.into()))
}
