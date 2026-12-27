//! Port of upstream IPAReader, ToStringIPA and ToStringSkolny.
use crate::phoneme::{Base, Sound, ASSIMILATED_SOFT, MARKED_SOFT, WORD};
use std::sync::OnceLock;

const BASES: [Base; 32] = {
    use Base::*;
    [
        A,
        B,
        V,
        Beta,
        H,
        G,
        D,
        E,
        Dzh,
        Dz,
        Zh,
        Z,
        I,
        K,
        L,
        M,
        LabiodentalM,
        N,
        O,
        P,
        R,
        S,
        T,
        U,
        ShortU,
        F,
        Kh,
        Ts,
        Ch,
        Sh,
        Y,
        J,
    ]
};
fn decode_properties(s: &str) -> String {
    let mut out = String::new();
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            assert_eq!(chars.next(), Some('u'), "unexpected properties escape");
            let hex: String = chars.by_ref().take(4).collect();
            out.push(char::from_u32(u32::from_str_radix(&hex, 16).unwrap()).unwrap());
        } else {
            out.push(c);
        }
    }
    out
}
#[derive(Clone, Debug)]
struct Entry {
    ipa: String,
    base: Base,
    softness: u8,
    reduced: bool,
}
fn entries() -> &'static [Entry] {
    static TABLE: OnceLock<Vec<Entry>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut rows = Vec::new();
        for row in include_str!("../resources/str/out_ipa.txt").lines() {
            if row.trim().is_empty() || row.starts_with('#') {
                continue;
            }
            let (k, v) = row.split_once('=').expect("IPA property");
            let (base, softness, reduced) = match k {
                "ɐ" => (Base::A, 0, true),
                "ə" => (Base::Y, 0, true),
                "j" => (Base::J, MARKED_SOFT, false),
                _ => {
                    let (symbol, softness) = k
                        .strip_suffix('ь')
                        .map_or((k, 0), |s| (s, ASSIMILATED_SOFT));
                    (
                        *BASES
                            .iter()
                            .find(|b| b.symbol() == symbol)
                            .expect("known base"),
                        softness,
                        false,
                    )
                }
            };
            rows.push(Entry {
                ipa: decode_properties(v),
                base,
                softness,
                reduced,
            });
        }
        rows.sort_by_key(|r| std::cmp::Reverse(r.ipa.chars().count()));
        rows
    })
}
pub fn parse(input: &str, word_index: usize) -> Result<Vec<Sound>, String> {
    let mut remaining = input;
    let mut out: Vec<Sound> = Vec::new();
    let mut stress = false;
    let mut previous: Option<usize> = None;
    while !remaining.is_empty() {
        if let Some(s) = remaining.strip_prefix(' ') {
            if let Some(i) = previous {
                out[i].boundary_after |= WORD;
            }
            remaining = s;
            continue;
        }
        if let Some(s) = remaining.strip_prefix('ˈ') {
            stress = true;
            remaining = s;
            continue;
        }
        if let Some(s) = remaining.strip_prefix('ː') {
            let i = previous.ok_or("length mark without sound")?;
            let copy = out[i].clone();
            out.push(copy);
            remaining = s;
            continue;
        }
        let entry = entries()
            .iter()
            .find(|r| remaining.starts_with(&r.ipa))
            .ok_or_else(|| format!("unknown IPA sequence {remaining:?} in {input:?}"))?;
        let stressed = stress && entry.base.vowel();
        if stressed {
            stress = false;
        }
        out.push(Sound {
            source: entry.ipa.clone(),
            base: entry.base,
            softness: entry.softness,
            stress: stressed,
            reduced: entry.reduced,
            boundary_after: 0,
            word_index,
        });
        previous = Some(out.len() - 1);
        remaining = &remaining[entry.ipa.len()..];
    }
    if stress {
        return Err(format!("unresolved IPA stress: {input}"));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn inventory_is_complete() {
        assert_eq!(entries().len(), 52);
        for entry in entries() {
            let parsed = parse(&entry.ipa, 0).unwrap();
            assert_eq!(parsed.len(), 1);
            assert_eq!(parsed[0].base, entry.base);
            assert_eq!(parsed[0].softness, entry.softness);
        }
    }
    #[test]
    fn stress_and_length() {
        let s = parse("ˈmʲas\u{032a}ːa", 2).unwrap();
        assert_eq!(s.len(), 5);
        assert!(s[1].stress);
        assert_eq!(s[2], s[3]);
        assert_eq!(s[0].softness, ASSIMILATED_SOFT);
        assert!(parse("ˈm", 0).is_err());
        assert!(parse("ː", 0).is_err());
    }
}

#[derive(Clone)]
struct Part {
    text: String,
    category: char,
    consonant: bool,
    stress: bool,
    space: bool,
    boundary: u8,
    stress_before: bool,
    first_word: usize,
    last_word: usize,
}
/// One output sound (a long consonant is one) with its stress mark and the space after it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unit {
    pub ipa: String,
    pub first_word: usize,
    pub last_word: usize,
}
fn output_map(data: &str) -> std::collections::BTreeMap<&str, String> {
    data.lines()
        .filter_map(|s| s.split_once('='))
        .map(|(k, v)| (k, decode_properties(v)))
        .collect()
}
fn ipa_map() -> &'static std::collections::BTreeMap<&'static str, String> {
    static M: OnceLock<std::collections::BTreeMap<&str, String>> = OnceLock::new();
    M.get_or_init(|| output_map(include_str!("../resources/str/out_ipa.txt")))
}
fn stress_patterns() -> &'static std::collections::BTreeMap<String, usize> {
    static M: OnceLock<std::collections::BTreeMap<String, usize>> = OnceLock::new();
    M.get_or_init(|| {
        include_str!("../resources/str/ipa_stress.txt")
            .lines()
            .map(|s| s.split('#').next().unwrap().trim())
            .filter(|s| !s.is_empty())
            .map(|s| {
                let p = s.chars().position(|c| c == 'ˈ').expect("stress pattern");
                (s.replace('ˈ', ""), p)
            })
            .collect()
    })
}
/// The word of every sound. Inserted sounds carry no index and take their neighbour's.
fn sound_words(sounds: &[Sound]) -> Vec<usize> {
    let mut out = vec![0; sounds.len()];
    for i in 0..sounds.len() {
        out[i] = if sounds[i].word_index != usize::MAX {
            sounds[i].word_index
        } else if i > 0 && sounds[i - 1].boundary_after & WORD == 0 {
            out[i - 1]
        } else {
            sounds[i..]
                .iter()
                .map(|h| h.word_index)
                .find(|&w| w != usize::MAX)
                .unwrap_or(if i > 0 { out[i - 1] } else { 0 })
        };
    }
    out
}
fn parts(sounds: &[Sound]) -> Result<Vec<Part>, String> {
    use crate::phoneme::{HYPHEN, PREFIX, PREPOSITION, ROOT};
    let mut parts: Vec<Part> = Vec::new();
    for (h, word) in sounds.iter().zip(sound_words(sounds)) {
        let symbol = h.full_symbol().map_err(str::to_owned)?;
        let text = ipa_map()
            .get(symbol.as_str())
            .ok_or_else(|| format!("no IPA for {symbol}"))?
            .clone();
        let category = if matches!(h.base, Base::ShortU | Base::J | Base::R) {
            'J'
        } else if h.base.vowel() {
            'H'
        } else if h.base.sonorant() {
            'S'
        } else {
            'Z'
        };
        parts.push(Part {
            text,
            category,
            consonant: !h.base.vowel(),
            stress: h.stress,
            space: h.boundary_after & (WORD | PREPOSITION) != 0,
            boundary: h.boundary_after,
            stress_before: false,
            first_word: word,
            last_word: word,
        });
    }
    let mut i = 1;
    while i < parts.len() {
        if parts[i - 1].consonant && parts[i].consonant && parts[i - 1].text == parts[i].text {
            let cur = parts.remove(i);
            let prior = parts[i - 1].boundary;
            if i > 1 {
                parts[i - 2].boundary |= prior;
                parts[i - 1].boundary = 0;
            }
            let prev = &mut parts[i - 1];
            prev.text.push('ː');
            prev.stress |= cur.stress;
            prev.space = cur.space;
            prev.boundary |= cur.boundary;
            prev.last_word = cur.last_word;
        } else {
            i += 1;
        }
    }
    for i in 0..parts.len() {
        if !parts[i].stress {
            continue;
        }
        let mut start = 0;
        let mut after_prefix = None;
        for j in (0..i).rev() {
            let h = &parts[j];
            if h.space || h.boundary & (ROOT | HYPHEN) != 0 {
                start = j + 1;
                break;
            }
            if h.category == 'H' {
                start = after_prefix.unwrap_or(j);
                break;
            }
            if h.boundary & PREFIX != 0 {
                after_prefix = Some(j + 1);
            }
        }
        let pattern: String = parts[start..=i].iter().map(|h| h.category).collect();
        let pos = if let Some(offset) = stress_patterns().get(&pattern) {
            start + offset
        } else {
            let mut found = 0;
            for j in (0..i).rev() {
                if parts[j].space {
                    found = j + 1;
                    break;
                }
                if parts[j].category == 'H' {
                    found = i - 1;
                    break;
                }
            }
            found
        };
        parts
            .get_mut(pos)
            .ok_or("invalid stress offset")?
            .stress_before = true;
    }
    if let Some(last) = parts.last_mut() {
        last.space = false;
    }
    Ok(parts)
}
impl Part {
    fn write(&self, out: &mut String) {
        if self.stress_before {
            out.push('ˈ');
        }
        out.push_str(&self.text);
        if self.space {
            out.push(' ');
        }
    }
}
pub fn format(sounds: &[Sound]) -> Result<String, String> {
    let mut out = String::new();
    for part in parts(sounds)? {
        part.write(&mut out);
    }
    Ok(out)
}
/// The pieces that `format` joins, each with the words it belongs to.
pub fn units(sounds: &[Sound], words: usize) -> Result<Vec<Unit>, String> {
    let mut out: Vec<Unit> = parts(sounds)?
        .iter()
        .map(|part| {
            let mut ipa = String::new();
            part.write(&mut ipa);
            Unit {
                ipa,
                first_word: part.first_word,
                last_word: part.last_word,
            }
        })
        .collect();
    // A word whose only sound was absorbed by its neighbour still has to be found there.
    for word in 0..words {
        if out
            .iter()
            .any(|u| u.first_word <= word && word <= u.last_word)
        {
            continue;
        }
        if let Some(unit) = out.iter_mut().find(|u| u.first_word > word) {
            unit.first_word = word;
        } else if let Some(unit) = out.last_mut() {
            unit.last_word = word;
        }
    }
    Ok(out)
}
pub fn format_school(sounds: &[Sound]) -> Result<String, String> {
    use crate::phoneme::PREPOSITION;
    static M: OnceLock<std::collections::BTreeMap<&str, String>> = OnceLock::new();
    let map = M.get_or_init(|| output_map(include_str!("../resources/str/out_skolny.txt")));
    let mut out = String::new();
    let mut prev = String::new();
    for h in sounds {
        let symbol = h.full_symbol().map_err(str::to_owned)?;
        let value = map
            .get(symbol.as_str())
            .ok_or_else(|| format!("no school notation for {symbol}"))?;
        if !h.base.vowel() && value == &prev {
            if out.ends_with(' ') {
                out.pop();
            }
            out.push(':');
        } else {
            out.push_str(value);
        }
        prev = value.clone();
        if h.stress {
            out.push('\u{0301}');
        }
        if h.boundary_after & (WORD | PREPOSITION) != 0 {
            out.push(' ');
        }
    }
    Ok(out.trim().to_owned())
}
