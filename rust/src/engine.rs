//! Native text-to-IPA conversion. Requires normalized, stressed input.
use crate::{dictionary::Dictionary, ipa, rules::Rules, word};

/// A piece of the IPA string and the input characters it was made from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Piece {
    pub ipa: String,
    /// Range of input characters: the word of the sound, or both words for a sound
    /// that merged across a word boundary.
    pub start: usize,
    pub end: usize,
    /// Where the last word that shares this piece begins (equal to `start` for one word).
    pub last_start: usize,
}

pub struct Engine {
    dictionary: Dictionary,
    rules: Rules,
    /// Reproduce Java exactly, its handling of capitals and of `'` included.
    strict: bool,
}

/// Letters of a word as BelG2P sees them; `-` depends on its neighbours.
pub fn is_letter(c: char) -> bool {
    "ёйцукенгшўзхфывапролджэячсмітьбюґ|ʼ\u{0301}".contains(c.to_lowercase().next().unwrap_or(c))
}

/// Character ranges of the words of a text.
pub fn word_ranges(chars: &[char], letter: impl Fn(char) -> bool) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut start = None;
    for i in 0..=chars.len() {
        let inside = i < chars.len()
            && (letter(chars[i])
                || (chars[i] == '-'
                    && i > 0
                    && i + 1 < chars.len()
                    && letter(chars[i - 1])
                    && letter(chars[i + 1])));
        match (inside, start) {
            (true, None) => start = Some(i),
            (false, Some(s)) => {
                out.push((s, i));
                start = None;
            }
            _ => {}
        }
    }
    out
}

impl Engine {
    pub fn new(dictionary: Dictionary) -> Result<Self, String> {
        Ok(Self {
            dictionary,
            rules: Rules::load()?,
            strict: false,
        })
    }

    /// An engine for comparison with the Java original.
    pub fn strict_upstream(dictionary: Dictionary) -> Result<Self, String> {
        Ok(Self {
            strict: true,
            ..Self::new(dictionary)?
        })
    }

    /// Sounds of a group of words without punctuation between them.
    fn convert(&self, words: &[&str]) -> Result<Vec<ipa::Unit>, String> {
        let (mut sounds, ctx) = word::initialize_group(words, &self.dictionary, !self.strict)?;
        let mut prev = (ipa::format(&sounds)?, ipa::format_school(&sounds)?);
        for _ in 1..100 {
            self.rules.pass(&mut sounds, &ctx)?;
            let next = (ipa::format(&sounds)?, ipa::format_school(&sounds)?);
            if next == prev {
                return ipa::units(&sounds, words.len());
            }
            prev = next;
        }
        Err("phonetic rule convergence limit exceeded".into())
    }

    pub fn words(&self, words: &[&str]) -> Result<String, String> {
        Ok(self.convert(words)?.into_iter().map(|u| u.ipa).collect())
    }

    /// The IPA of a text in pieces that remember their input characters.
    pub fn pieces(&self, input: &[char]) -> Result<Vec<Piece>, String> {
        let strict = self.strict;
        // Repeated spaces count as one; `at` keeps the original positions.
        let mut at = Vec::with_capacity(input.len());
        for (i, &c) in input.iter().enumerate() {
            if c != ' ' || i == 0 || input[i - 1] != ' ' {
                at.push(i);
            }
        }
        let chars: Vec<char> = at.iter().map(|&i| input[i]).collect();
        let ranges = word_ranges(&chars, |c| is_letter(c) || (strict && c == '\''));

        fn push(out: &mut Vec<Piece>, c: char, i: usize) {
            out.push(Piece {
                ipa: c.to_string(),
                start: i,
                end: i + 1,
                last_start: i,
            });
        }
        fn spaced(out: &[Piece]) -> bool {
            out.last().is_some_and(|p| p.ipa.ends_with(' '))
        }

        let mut out: Vec<Piece> = Vec::new();
        let mut group: Vec<(usize, usize)> = Vec::new();
        let flush = |out: &mut Vec<Piece>, group: &mut Vec<(usize, usize)>| -> Result<(), String> {
            if group.is_empty() {
                return Ok(());
            }
            let words: Vec<String> = group.iter().map(|&(a, b)| chars[a..b].iter().collect()).collect();
            for unit in self.convert(&words.iter().map(String::as_str).collect::<Vec<_>>())? {
                let (first, last) = (group[unit.first_word], group[unit.last_word]);
                out.push(Piece {
                    ipa: unit.ipa,
                    start: at[first.0],
                    end: at[last.1 - 1] + 1,
                    last_start: at[last.0],
                });
            }
            group.clear();
            Ok(())
        };

        let mut ranges = ranges.into_iter().peekable();
        let mut i = 0;
        while i < chars.len() {
            if let Some(&(a, b)) = ranges.peek() {
                if a == i {
                    group.push((a, b));
                    ranges.next();
                    i = b;
                    continue;
                }
            }
            if chars[i] == ' ' {
                if group.is_empty() {
                    push(&mut out, ' ', at[i]);
                }
            } else {
                flush(&mut out, &mut group)?;
                if i > 0 && chars[i - 1] == ' ' && !spaced(&out) {
                    push(&mut out, ' ', at[i - 1]);
                }
                push(&mut out, chars[i], at[i]);
            }
            i += 1;
        }
        flush(&mut out, &mut group)?;
        if chars.last() == Some(&' ') && !spaced(&out) {
            push(&mut out, ' ', at[chars.len() - 1]);
        }
        Ok(out)
    }

    pub fn text(&self, text: &str) -> Result<String, String> {
        let chars: Vec<char> = text.chars().collect();
        Ok(self.pieces(&chars)?.into_iter().map(|p| p.ipa).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn text_boundaries() {
        let e = Engine::new(Dictionary::default()).unwrap();
        for (input, expected) in [
            ("кі.", "kʲi."),
            ("лё  кі", "lʲɔ kʲi"),
            ("лё,  кі", "lʲɔ, kʲi"),
            ("лё  .", "lʲɔ ."),
            ("  лё  ", " lʲɔ "),
            ("- лё -", "- lʲɔ -"),
            ("па-беларуску", "pabʲɛɫarus̪ku"),
            ("", ""),
            ("   ", " "),
            ("  ,  ", " , "),
        ] {
            assert_eq!(e.text(input).unwrap(), expected, "{input:?}");
        }
    }
    #[test]
    fn a_long_consonant_belongs_to_both_words() {
        let e = Engine::new(Dictionary::default()).unwrap();
        let text: Vec<char> = "наш  шум".chars().collect();
        let pieces = e.pieces(&text).unwrap();
        let shared: Vec<_> = pieces.iter().filter(|p| p.start != p.last_start).collect();
        assert_eq!(shared.len(), 1);
        assert_eq!((shared[0].ipa.as_str(), shared[0].start, shared[0].last_start, shared[0].end), ("ʂː", 0, 5, 8));
    }
}
