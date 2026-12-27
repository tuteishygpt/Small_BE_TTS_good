//! IPA -> the 106 TTS symbols. Port of `phonemize_from_belg2p_ipa` in be_ipa_map.py.
use std::{collections::HashMap, sync::OnceLock};
use unicode_general_category::{get_general_category, GeneralCategory};
use unicode_normalization::UnicodeNormalization;

pub const BOS: usize = 1;
pub const EOS: usize = 2;
pub const SPACE: usize = 3;
pub const UNKNOWN: usize = 4;
const PUNCTUATION: std::ops::Range<usize> = 5..17;

/// Input characters of a symbol: start, end, start of the last word that shares it.
pub type Span = (usize, usize, usize);

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Tokens {
    pub ids: Vec<usize>,
    pub stress: Vec<u8>,
    pub unknown: Vec<char>,
    pub spans: Vec<Span>,
}

struct Tables {
    symbols: Vec<&'static str>,
    ids: HashMap<&'static str, usize>,
    phones: HashMap<&'static str, usize>,
    longest: usize,
}
fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| {
        let symbols: Vec<_> = include_str!("../resources/symbols.txt").lines().collect();
        let ids: HashMap<_, _> = symbols.iter().enumerate().map(|(i, &s)| (s, i)).collect();
        let phones: HashMap<_, _> = include_str!("../resources/ipa_map.tsv")
            .lines()
            .map(|row| row.split_once('\t').expect("IPA map row"))
            .map(|(ipa, symbol)| (ipa, ids[symbol]))
            .collect();
        let longest = phones.keys().map(|k| k.chars().count()).max().unwrap_or(0);
        Tables { symbols, ids, phones, longest }
    })
}
pub fn symbols() -> &'static [&'static str] {
    &tables().symbols
}
pub fn is_phone(id: usize) -> bool {
    id >= PUNCTUATION.end
}
pub fn is_sounding(id: usize) -> bool {
    is_phone(id) || id == UNKNOWN
}
fn is_vowel(id: usize) -> bool {
    matches!(symbols()[id], "a" | "ɐ" | "ɛ" | "i" | "ɔ" | "u" | "ɨ" | "ə" | "ɪ")
}
/// `str.isspace` of Python.
pub fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}
fn quote(c: char) -> char {
    match c {
        '‘' | '’' | '‚' | '‛' | '`' | '´' => '\'',
        '“' | '”' | '„' | '‟' | '«' | '»' => '"',
        '–' | '―' => '—',
        '[' | '{' => '(',
        ']' | '}' => ')',
        _ => c,
    }
}

/// Replace every match; `find` gives the length of a match at a position.
fn replace(text: Vec<(char, Span)>, with: char, find: impl Fn(&[(char, Span)]) -> usize) -> Vec<(char, Span)> {
    let mut out = Vec::with_capacity(text.len());
    let mut i = 0;
    while i < text.len() {
        let length = find(&text[i..]);
        if length == 0 {
            out.push(text[i]);
            i += 1;
        } else {
            let (first, last) = (text[i].1, text[i + length - 1].1);
            out.push((with, (first.0, last.1, last.2)));
            i += length;
        }
    }
    out
}
fn run(text: &[(char, Span)], c: char) -> usize {
    text.iter().take_while(|x| x.0 == c).count()
}

/// Symbols of an IPA string given in pieces.
pub fn tokenize<'a>(pieces: impl IntoIterator<Item = (&'a str, Span)>) -> Tokens {
    let tables = tables();
    let mut text = Vec::new();
    for (piece, span) in pieces {
        text.extend(piece.nfc().map(|c| (quote(c), span)));
    }
    let text = replace(text, '…', |t| match run(t, '.') {
        n if n >= 3 => n,
        _ => 0,
    });
    let text = replace(text, '—', |t| match run(t, '-') {
        n if n >= 2 => n,
        _ if t.len() >= 3 && is_space(t[0].0) && t[1].0 == '-' && is_space(t[2].0) => 3,
        _ => 0,
    });
    let text = replace(text, ' ', |t| run(&t[..1], '-'));

    let mut out = Tokens::default();
    let mut push = |id: usize, stress: u8, span: Span, unknown: Option<char>| {
        out.ids.push(id);
        out.stress.push(stress);
        out.spans.push(span);
        out.unknown.extend(unknown);
    };
    push(BOS, 0, (0, 0, 0), None);
    let mut last = BOS;
    let mut pending_stress = 0;
    let mut pending_space: Option<Span> = None;
    let mut i = 0;
    while i < text.len() {
        let (c, span) = text[i];
        let mark = match c {
            'ˈ' => 1,
            'ˌ' => 2,
            _ => 0,
        };
        if mark != 0 {
            if pending_stress == 0 {
                pending_stress = mark;
            }
            i += 1;
            continue;
        }
        if is_space(c) {
            pending_space = Some(span);
            i += 1;
            continue;
        }
        let mut buffer = [0; 4];
        if let Some(&id) = tables.ids.get(&*c.encode_utf8(&mut buffer)).filter(|id| PUNCTUATION.contains(id)) {
            pending_space = None;
            pending_stress = 0;
            if last != id {
                push(id, 0, span, None);
                last = id;
            }
            i += 1;
            continue;
        }
        let found = (1..=tables.longest.min(text.len() - i)).rev().find_map(|n| {
            let key: String = text[i..i + n].iter().map(|x| x.0).collect();
            tables.phones.get(key.as_str()).map(|&id| (id, n))
        });
        let skipped = c == 'ː'
            || matches!(get_general_category(c), GeneralCategory::Format | GeneralCategory::NonspacingMark);
        if found.is_some() || !skipped {
            if let Some(space) = pending_space.take() {
                if is_sounding(last) {
                    push(SPACE, 0, space, None);
                }
            }
        }
        match found {
            Some((id, n)) => {
                let end = text[i + n - 1].1;
                let stress = if is_vowel(id) { std::mem::take(&mut pending_stress) } else { 0 };
                push(id, stress, (span.0, end.1.max(span.1), span.2), None);
                last = id;
                i += n;
            }
            None => {
                if !skipped {
                    push(UNKNOWN, 0, span, Some(c));
                    last = UNKNOWN;
                }
                i += 1;
            }
        }
    }
    let end = text.last().map_or(0, |x| x.1 .1);
    push(EOS, 0, (end, end, end), None);
    out
}
