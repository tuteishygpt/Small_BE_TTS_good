//! Text -> stress -> IPA -> symbols, with `*focus*` and position marks.
use crate::{
    dictionary::Dictionary,
    engine::{is_letter, word_ranges, Engine},
    normalization::{self, Reason},
    spoken,
    stress::{Stress, ACUTE},
    stress_ml::is_vowel,
    tokens::{self, Tokens},
};
use unicode_normalization::{char::canonical_combining_class, UnicodeNormalization};

/// Private-use character that marks a position in the text (`[speed=...]` in liltts).
pub const MARK: char = '\u{e000}';

#[derive(Debug, Clone, Default)]
pub struct Phonemes {
    pub tokens: Tokens,
    /// For every MARK, the symbol where the next word begins.
    pub marks: Vec<usize>,
    /// 1 for the symbols of `*starred*` words; none when the text has no such words.
    pub focus: Option<Vec<u8>>,
    /// The text as it was read: with stress marks.
    pub stressed: String,
    pub ipa: String,
}

/// A character and the range of the original characters it stands for.
#[derive(Clone, Copy)]
struct Letter {
    c: char,
    start: usize,
    end: usize,
}

pub struct Frontend {
    engine: Engine,
    stress: Stress,
}

fn vowel(c: char) -> bool {
    c.to_lowercase().next().is_some_and(is_vowel)
}

/// Compose letters, unify apostrophes, stress marks and hyphens, drop invisible characters.
fn normalize(text: &[(char, usize)]) -> Vec<Letter> {
    let mut composed: Vec<Letter> = Vec::with_capacity(text.len());
    let mut i = 0;
    while i < text.len() {
        let mut stop = i + 1;
        while stop < text.len() && canonical_combining_class(text[stop].0) != 0 {
            stop += 1;
        }
        let (start, end) = (text[i].1, text[stop - 1].1 + 1);
        for c in text[i..stop].iter().map(|x| x.0).nfc() {
            match c {
                '\u{ad}' | '\u{200b}'..='\u{200d}' | '\u{2060}' | '\u{feff}' => {}
                '\u{2010}' | '\u{2011}' => composed.push(Letter { c: '-', start, end }),
                _ => composed.push(Letter { c, start, end }),
            }
        }
        i = stop;
    }
    let mut out: Vec<Letter> = Vec::with_capacity(composed.len());
    for (i, &x) in composed.iter().enumerate() {
        let before = out.last().map(|p| p.c);
        let after = composed.get(i + 1).map(|n| n.c);
        let letter = |c: Option<char>| c.is_some_and(|c| is_letter(c) && c != '|' && c != 'ʼ');
        let c = match x.c {
            '´' if before.is_some_and(vowel)
                && !after.is_some_and(|c| "еёюяіЕЁЮЯІ".contains(c)) =>
            {
                ACUTE
            }
            '\'' | '’' | '‘' | '`' | '´' | 'ʼ' if letter(before) && letter(after) => 'ʼ',
            'ʼ' => '\'',
            c => c,
        };
        if c == ACUTE && !before.is_some_and(vowel) {
            continue;
        }
        out.push(Letter { c, ..x });
    }
    out
}

/// `*word*` markers: the text without them and the ranges they enclosed.
fn take_focus(text: Vec<(char, usize)>) -> (Vec<(char, usize)>, Vec<(usize, usize)>) {
    let mut out = Vec::with_capacity(text.len());
    let mut ranges = Vec::new();
    let mut i = 0;
    while i < text.len() {
        if text[i].0 == '*' {
            let length = text[i + 1..]
                .iter()
                .take_while(|x| x.0 != '*' && x.0 != '\n')
                .count();
            let close = i + 1 + length;
            if length > 0 && text.get(close).is_some_and(|x| x.0 == '*') {
                ranges.push((text[i].1, text[close].1));
                out.extend_from_slice(&text[i + 1..close]);
                i = close + 1;
                continue;
            }
        }
        out.push(text[i]);
        i += 1;
    }
    (out, ranges)
}

impl Frontend {
    pub fn new() -> Result<Self, String> {
        let dictionary = Dictionary::from_compact(&include_bytes!("../data/dictionary.fst")[..])
            .map_err(|e| e.to_string())?;
        Ok(Self {
            engine: Engine::new(dictionary)?,
            stress: Stress::load(
                include_bytes!("../data/stresses-stat.dawg2"),
                include_bytes!("../data/stresses-nohomographs.dawg2"),
                include_bytes!("../data/stress_ml.safetensors"),
                include_str!("../data/stress_ml_config.json"),
            )?,
        })
    }

    pub fn stress(&self) -> &Stress {
        &self.stress
    }
    pub fn stress_mut(&mut self) -> &mut Stress {
        &mut self.stress
    }

    fn add_stress(&self, text: Vec<Letter>) -> Vec<Letter> {
        let chars: Vec<char> = text.iter().map(|x| x.c).collect();
        let mut out = Vec::with_capacity(text.len() + text.len() / 5);
        let mut done = 0;
        for (a, b) in word_ranges(&chars, is_letter) {
            out.extend_from_slice(&text[done..a]);
            done = b;
            let word = &text[a..b];
            if word.iter().any(|x| x.c == ACUTE) {
                out.extend_from_slice(word);
                continue;
            }
            // "|" separates roots for BelG2P and is no part of the spelling.
            let plain: String = word.iter().map(|x| x.c).filter(|&c| c != '|').collect();
            let positions = self.stress.positions(&plain);
            let mut at = 0;
            for &x in word {
                out.push(x);
                if x.c != '|' {
                    if positions.contains(&at) {
                        out.push(Letter { c: ACUTE, ..x });
                    }
                    at += 1;
                }
            }
        }
        out.extend_from_slice(&text[done..]);
        out
    }

    /// The text as it is read, with a stress mark in every word that carries stress.
    pub fn stressed(&self, text: &str) -> String {
        self.stressed_as_written(&self.normalize(text))
    }

    /// [`Self::stressed`] without normalization.
    pub fn stressed_as_written(&self, text: &str) -> String {
        let text: Vec<_> = text.chars().zip(0..).collect();
        self.add_stress(normalize(&text))
            .iter()
            .map(|x| x.c)
            .collect()
    }

    /// The text with numbers, dates, units, abbreviations and foreign words written out as they are read.
    /// `*word*` and `[speed=0.8]...[/speed]` stay around the same words.
    pub fn normalize(&self, text: &str) -> String {
        let text: Vec<_> = text.chars().zip(0..).collect();
        let text: String = normalize(&text).iter().map(|x| x.c).collect();
        spoken::read_marked(&text, Some(spoken::Gender::get()))
    }

    /// Why the text cannot be read as it is written, see [`normalization`].
    pub fn needs_normalization(&self, text: &str) -> Option<(Reason, String)> {
        let text: Vec<_> = text.chars().zip(0..).collect();
        let text: String = normalize(&text).iter().map(|x| x.c).collect();
        normalization::needs_normalization(&text)
    }

    pub fn ipa(&self, text: &str) -> Result<String, String> {
        self.engine.text(&self.stressed(text))
    }

    /// [`Self::ipa`] without normalization.
    pub fn ipa_as_written(&self, text: &str) -> Result<String, String> {
        self.engine.text(&self.stressed_as_written(text))
    }

    /// Symbols of a text as it is read. `*` is markup only when `focus` is set.
    pub fn phonemize(&self, text: &str, focus: bool) -> Result<Phonemes, String> {
        self.phonemize_as_written(&self.normalize(text), focus)
    }

    /// [`Self::phonemize`] without normalization: for transcripts, which must say what the speaker said.
    pub fn phonemize_as_written(&self, text: &str, focus: bool) -> Result<Phonemes, String> {
        let mut source: Vec<(char, usize)> = text.chars().zip(0..).collect();
        let mut ranges = Vec::new();
        if focus {
            (source, ranges) = take_focus(source);
        }
        let marks: Vec<usize> = source.iter().filter(|x| x.0 == MARK).map(|x| x.1).collect();
        source.retain(|x| x.0 != MARK);

        let letters = self.add_stress(normalize(&source));
        let chars: Vec<char> = letters.iter().map(|x| x.c).collect();
        let pieces = self.engine.pieces(&chars)?;
        let tokens = tokens::tokenize(pieces.iter().map(|p| {
            (
                p.ipa.as_str(),
                (
                    letters[p.start].start,
                    letters[p.end - 1].end,
                    letters[p.last_start].start,
                ),
            )
        }));

        let sounding = |i: usize| tokens::is_sounding(tokens.ids[i]);
        let marks = marks
            .into_iter()
            .map(|at| {
                (0..tokens.ids.len())
                    .find(|&i| sounding(i) && tokens.spans[i].2 > at)
                    .unwrap_or(tokens.ids.len() - 1)
            })
            .collect();
        let flags: Vec<u8> = (0..tokens.ids.len())
            .map(|i| {
                let (start, end, _) = tokens.spans[i];
                (sounding(i) && ranges.iter().any(|&(a, b)| start < b && end > a)) as u8
            })
            .collect();
        Ok(Phonemes {
            marks,
            focus: flags.contains(&1).then_some(flags),
            stressed: chars.iter().collect(),
            ipa: pieces.iter().map(|p| p.ipa.as_str()).collect(),
            tokens,
        })
    }
}
