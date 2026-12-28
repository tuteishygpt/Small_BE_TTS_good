//! Initials, acronyms, abbreviations, foreign words and internet addresses.
use super::{
    agreement::case_after,
    numbers::{noun, number, NONE},
    re::{ahead, find, is, put, re, sub, Found},
    tables::*,
};

fn look(list: &[(&str, &'static str)], key: &str) -> Option<&'static str> {
    list.iter().find(|x| x.0 == key).map(|x| x.1)
}

fn capital(word: &str) -> String {
    let mut chars = word.chars();
    chars.next().map_or(String::new(), |c| c.to_uppercase().chain(chars).collect())
}

/// Names of the letters of `text`.
pub fn spell(text: &str) -> String {
    text.chars()
        .map(|c| look(NAMES, &c.to_string()).map_or(c.to_string(), String::from))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Stress on the last vowel.
fn stressed(text: &str) -> String {
    put(re!(r"([аеёіоуыэюя])(?=[^аеёіоуыэюя]*$)"), text, "$1\u{301}")
}

pub fn initials(s: &str) -> String {
    let s = sub(re!(r"(?<![\p{L}\p{M}])(Дж|[А-ЯЁІЎ])\. *([А-ЯЁІЎ][а-яёіў]+)"), s, |m| {
        let (a, w) = (m.get(1), m.get(2));
        if a == "Дж" {
            return format!("Джэй {w}");
        }
        look(PEOPLE, &format!("{a}{w}")).map_or(m.all().into(), |name| format!("{name} {w}"))
    });
    let s = sub(
        re!(r"(?<![\p{L}\p{M}])([А-ЯЁІЎ])\. *(?:([А-ЯЁІЎ])\. *)?(?=[А-ЯЁІЎ][а-яёіў])"),
        &s,
        |m| {
            let (a, b) = (m.get(1), m.get(2));
            if a == "Г" && b.is_empty() && is(re!(r"^(Мінск|Брэст|Гродн|Гомел|Магілёў|Віцебск)"), m.after(10)) {
                return m.all().into();
            }
            spell(&format!("{a}{b}")) + " "
        },
    );
    sub(re!(r"(?<![\p{L}\u0301])[А-ЯЁІЎ]{2,}(?![\p{L}\u0301])"), &s, |m| {
        let w = m.all();
        if let Some(word) = look(SPOKEN, w) {
            word.into()
        } else if LETTERS.contains(&w) || !is(re!("[АЕЁІОУЫЭЮЯ]"), w) {
            stressed(&spell(w).replace(' ', ""))
        } else {
            w.into()
        }
    })
}

fn saint(name: &str) -> &'static str {
    if SAINTS.contains(&name) {
        "святая"
    } else if name.ends_with("аў") || name.ends_with("оў") {
        "святых"
    } else if name.ends_with(['ы', 'і']) {
        "святой"
    } else if name.ends_with(['а', 'я']) {
        "святога"
    } else {
        "святы"
    }
}

pub fn abbreviations(s: &str) -> String {
    let near = |pre: &str| ["на", "у", "ў", "па"].contains(&pre);
    let s = sub(re!(r"(?<!\p{L})ст\. *м\.", "iu"), s, |m| {
        let pre = m.before();
        let end = if case_after(&pre) == 'g' || near(&pre) { "і" } else { "я" };
        format!("станцы{end} метро")
    });
    let s = sub(re!(r"(?<!\p{L})(пр-т|б-р|р-н|к-т|т\/с|с\/г)(?!\p{L})\.?", "iu"), &s, |m| {
        let pre = m.before();
        let form = if case_after(&pre) == 'g' {
            'g'
        } else if near(&pre) {
            'l'
        } else {
            NONE
        };
        let root = match m.get(1).to_lowercase().as_str() {
            "пр-т" => "праспект",
            "б-р" => "бульвар",
            "р-н" => "раён",
            "к-т" => "кінатэатр",
            "т/с" => return "тээ́с".into(),
            _ => {
                let next = find(re!(r"^ ([а-яёіў]+)", "iu"), &m.text[m.range().end..]).map_or("", |m| m.get(1));
                let end = if next.ends_with(['ы', 'і']) {
                    "ыя"
                } else if next.ends_with(['о', 'е']) {
                    "ае"
                } else if next.ends_with(['а', 'я']) {
                    "ая"
                } else {
                    "ы"
                };
                return format!("сельскагаспадарч{end}");
            }
        };
        let word = noun(root, 1.0, form);
        if is(re!("^[А-Я]"), m.get(1)) {
            capital(&word)
        } else {
            word
        }
    });
    let s = put(re!(r"(?<!\p{L})сац\. *пед(?!\p{L})\.?", "iu"), &s, "сацыяльны педагог");
    sub(
        // Unlike upstream, no abbreviation after a hyphen: "чорна-бел."
        re!(r"(?<![\p{L}\p{M}\-])(рт\. *сл|і +г\. *[дп]|т\. *зв|г\. *зн|н\. *э|[а-яёіў]{1,7})\.|(?<![\p{L}\p{M}])(млн|млрд)(?!\p{L})", "iu"),
        &s,
        abbreviation,
    )
}

fn abbreviation(m: &Found) -> String {
    let word = m.opt(1).unwrap_or(m.get(2));
    let key = word.to_lowercase().replace(' ', "");
    if let Some(language) = look(LANGUAGES, &key) {
        return format!("па-{language}");
    }
    let Some(full) = look(SHORT, &key) else {
        return m.all().into();
    };
    let pre = m.before();
    let next = m.after(28);
    // Unlike upstream, "цвёрдых тэл." is about bodies: a telephone has its number after it.
    if key == "тэл" && (is(re!(r"^ *(?:[А-ЯЁІЎ]|$)"), next) || pre.ends_with("ых") || pre.ends_with("іх")) {
        return m.all().into();
    }
    if key == "д" && is(re!(r"^ +[А-ЯЁІЎ]"), next) {
        return "вёска".into();
    }
    if key == "св" || key == "сьв" {
        let name = find(re!(r"^ +([А-ЯЁІЎ][а-яёіў]+)"), next).map_or("", |m| m.get(1));
        let title = saint(name).replacen("св", &key, 1);
        return if is(re!(r"вул\. $", "iu"), m.left(5)) && word.starts_with('С') { capital(&title) } else { title };
    }
    if key == "т.зв" && is(re!(r"^ +[а-яёіў]+[ая](?!\p{L})", "iu"), next) {
        return "так званая".into();
    }
    let place = match key.as_str() {
        "г" => Some(("горадзе", "горада")),
        "вул" => Some(("вуліцы", "вуліцы")),
        "пр" => Some(("праспекце", "праспекта")),
        "пл" => Some(("плошчы", "плошчы")),
        "стар" => Some(("старонцы", full)),
        _ => None,
    };
    match (place, pre.as_str()) {
        (Some((there, _)), "у" | "ў" | "на" | "па") => there,
        (Some((_, from)), "да" | "з" | "ад") => from,
        _ => full,
    }
    .into()
}

fn english_letter(c: char) -> &'static str {
    LETTER_NAMES[(c.to_ascii_lowercase() as u8 - b'a') as usize]
}

pub fn spell_english(word: &str) -> String {
    stressed(&word.chars().map(english_letter).collect::<String>())
}

fn familiar(word: &str) -> Option<&'static str> {
    look(FAMILIAR, &word.to_lowercase())
}

/// "NGC 224", "Ту B2"
pub fn catalog_numbers(s: &str) -> String {
    sub(re!(r"(?<!\p{L})([A-Z]{2,5}) *(\d+(?:[.\-]\d+)*)(?![\p{L}\d])"), s, |m| {
        let w = m.get(1);
        if !CATALOGS.contains(&w) && (familiar(w).is_some() || is(re!(r"^(USD|EUR|BYN|[XIV]+)$"), w)) {
            return m.all().into();
        }
        let n = sub(re!(r"\d+"), m.get(2), |m| number(m.all(), NONE, NONE)).replace('.', " кропка ");
        format!("{} {n}", spell_english(w))
    })
}

pub fn read_latin(w: &str) -> String {
    if CATALOGS.contains(&w) || w == "SBa" {
        return spell_english(w);
    }
    if familiar(w).is_none() {
        if let Some(m) = find(re!(r"^([A-Z][a-z]+)([A-Z]{2,})$"), w) {
            return latin(m.get(1)) + &latin(m.get(2));
        }
    }
    match w.chars().next() {
        Some(c) if w.len() == 1 => english_letter(c).into(),
        _ => latin(w),
    }
}

/// A foreign word by the sounds of its letters.
pub fn latin(w: &str) -> String {
    if let Some(word) = familiar(w) {
        return word.into();
    }
    let word = w.to_lowercase();
    let key = put(re!(r"(?<=[a-z][^aeiouy])e$"), &word, "");
    let key = put(re!(r"(?<!a)y$"), &key, "і");
    let s = sub(re!(r"sch|sh|ch|th|ph|zh|kh|ck|qu|oo|ee|ea|ay|ye|ya|yu|yo|[a-z]"), &key, |m| {
        let x = m.all();
        // The next letter is looked for in the word itself, before the changes at its end.
        let next = |set: &str| ahead(&word, m.range().start + 1, 1).chars().any(|c| set.contains(c));
        if x == "c" && next("eiy") {
            "с".into()
        } else if x == "u" && m.left(1).contains(['a', 'e', 'o']) && !next("aeiouy") {
            "ў".into()
        } else {
            look(SOUNDS, x).unwrap_or(x).into()
        }
    });
    let s = put(re!(r"(?<=[рчшж])ю"), &s, "у");
    let s = put(re!(r"(?<=[тдрчшж])е"), &s, "э");
    let s = put(re!(r"(?<=[рчшж])і"), &s, "ы");
    s.replace("ті", "ці").replace("ді", "дзі")
}

/// Latin letters inside Cyrillic words.
pub fn mixed(s: &str) -> String {
    sub(re!(r"[\p{L}\u0301]+"), s, |m| {
        let w = m.all();
        if is(re!(r"^[XІIVХ]+$"), w) || !is(re!("[а-яёіў]", "iu"), w) {
            return w.into();
        }
        sub(re!("[a-z]", "iu"), w, |m| look(TWINS, m.all()).map_or_else(|| latin(m.all()), String::from))
    })
}

fn domain_part(w: &str) -> String {
    match w.chars().next() {
        Some(c) if w.len() == 1 => english_letter(c).into(),
        _ if w.len() < 5 && !is(re!("[aeiouy]", "iu"), w) && familiar(w).is_none() => spell_english(w),
        _ => latin(w),
    }
}

fn address(v: &str) -> String {
    if is(re!(r"^[A-Z]\.[A-Z][a-z]{2,}$"), v) {
        let first = v.chars().next().map_or("", |c| if c == 'O' { "о" } else { english_letter(c) });
        return format!("{first} {}", latin(&v[2..]));
    }
    let bare = put(re!(r"^https?:\/\/", "i"), v, "");
    let bare = put(re!(r"^www\.(?!.*@)", "i"), &bare, "");
    let bare = bare.split(['?', '#']).next().unwrap_or("");
    let mut parts = bare.split('/');
    let host = parts.next().unwrap_or("");
    let path: Vec<&str> = parts.collect();
    let site = sub(re!("[a-z]+", "i"), host, |m| domain_part(m.all()));
    let site = sub(re!(r"[.@_\-]"), &site, |m| {
        match m.all() {
            "." => " кропка ",
            "@" => " слімак ",
            "_" => " падкрэсліванне ",
            _ => " злучок ",
        }
        .into()
    });
    if host.contains('@') {
        return site;
    }
    if is(re!(r"^(goo\.gl|bit\.ly|t\.co|tinyurl\.com|is\.gd|ow\.ly|youtu\.be)$", "i"), host) {
        return "спасылка".into();
    }
    // Telegram post URLs carry the channel name before the post number.
    let last = path.iter().rev().find(|p| !p.is_empty()).copied().unwrap_or("");
    let name = if host.eq_ignore_ascii_case("t.me") && is(re!(r"^\d+$"), last) { path[0] } else { last };
    if name.is_empty() || name.contains('.') {
        return site;
    }
    if path.len() > 3 || is(re!("^(watch|viewer|viewform)$", "i"), name) {
        return format!("спасылка на {site}");
    }
    if !(2..=28).contains(&name.chars().count())
        || !is(re!("^[a-zа-яёіў]+(?:[_-][a-zа-яёіў]+)*$", "i"), name)
        || !is(re!("[aeiouyаеёіоуыюяэ]", "i"), name)
        || is(re!("[a-z][A-Z]{2}|[A-Z][a-z][A-Z]"), name)
    {
        return site;
    }
    let label: Vec<String> = name
        .split(['_', '-'])
        .map(|w| if w.starts_with(|c: char| c.is_ascii_alphabetic()) { latin(w) } else { w.into() })
        .collect();
    let site = if host.eq_ignore_ascii_case("instagram.com") { "інстаграм".into() } else { site };
    format!("{site}, {}", label.join(" "))
}

pub fn addresses(s: &str) -> String {
    sub(
        re!(r"(?<![\w@.+\-])(?:https?:\/\/)?(?:[\w.+\-]+@)?(?:[\w\-]+\.)+[a-z]{2,}(?:[\/?#][\wа-яёіў.\/?#=%&+\-]*[\wа-яёіў\/\-]|\/)?(?!\w)", "i"),
        s,
        |m| address(m.all()),
    )
}
