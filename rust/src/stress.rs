//! Lexical stress after BelVoice: the most frequent reading of a homograph (StressStat),
//! the grammar database (StressNoHomographs), then the neural model (StressML).
use crate::stress_ml::{is_vowel, StressMl};
use std::{collections::HashMap, sync::Mutex};

pub const ACUTE: char = '\u{0301}';

/// Reader of the dawgdic format that BelVoice stores in `*.dawg2`.
struct Dawg(Vec<u32>);
impl Dawg {
    fn load(bytes: &[u8]) -> Result<Self, String> {
        let words: Vec<u32> = bytes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        match words.split_first() {
            Some((&count, units)) if units.len() == count as usize && !units.is_empty() => Ok(Self(units.to_vec())),
            _ => Err("damaged stress dictionary".into()),
        }
    }
    fn offset(unit: u32) -> usize {
        ((unit >> 10) << ((unit & (1 << 9)) >> 6)) as usize
    }
    fn get(&self, key: &str) -> Option<usize> {
        let mut at = 0;
        for &byte in key.as_bytes() {
            let next = at ^ Self::offset(self.0[at]) ^ byte as usize;
            if self.0.get(next)? & 0x8000_00ff != byte as u32 {
                return None;
            }
            at = next;
        }
        let unit = self.0[at];
        if unit >> 8 & 1 == 0 {
            return None;
        }
        Some((self.0.get(at ^ Self::offset(unit))? & 0x7fff_ffff) as usize)
    }
}

pub struct Stress {
    homographs: Dawg,
    words: Dawg,
    model: StressMl,
    /// Lower-case word without stress -> positions of its stressed letters.
    user: HashMap<String, Vec<usize>>,
    guessed: Mutex<HashMap<String, Vec<usize>>>,
}

fn vowel_position(word: &[char], number: usize) -> Option<usize> {
    (0..word.len())
        .filter(|&i| word[i].to_lowercase().next().is_some_and(is_vowel))
        .nth(number)
}

impl Stress {
    pub fn load(homographs: &[u8], words: &[u8], weights: &[u8], config: &str) -> Result<Self, String> {
        Ok(Self {
            homographs: Dawg::load(homographs)?,
            words: Dawg::load(words)?,
            model: StressMl::load(weights, config)?,
            user: HashMap::new(),
            guessed: Mutex::new(HashMap::new()),
        })
    }

    pub fn model(&self) -> &StressMl {
        &self.model
    }

    /// Add words with marked stress; a word without a mark is left unstressed.
    pub fn add_word(&mut self, stressed: &str) -> Result<(), String> {
        let mut plain = String::new();
        let mut positions = Vec::new();
        let mut count = 0;
        for c in stressed.trim().to_lowercase().replace(['\'', '’'], "ʼ").chars() {
            if c == ACUTE {
                if !plain.chars().last().is_some_and(is_vowel) {
                    return Err(format!("stress must follow a vowel: {stressed:?}"));
                }
                positions.push(count - 1);
            } else {
                plain.push(c);
                count += 1;
            }
        }
        if plain.is_empty() || !plain.chars().all(|c| c == '-' || crate::engine::is_letter(c)) {
            return Err(format!("not a Belarusian word: {stressed:?}"));
        }
        self.user.insert(plain, positions);
        Ok(())
    }

    fn known(&self, word: &str) -> Option<Vec<usize>> {
        let lower = word.to_lowercase();
        if let Some(positions) = self.user.get(&lower) {
            return Some(positions.clone());
        }
        let look = |word: &str, lower: &str| {
            [&self.homographs, &self.words]
                .into_iter()
                .find_map(|d| d.get(word).or_else(|| d.get(lower)))
        };
        let number = look(word, &lower).or_else(|| {
            // The dictionaries hold "увазе", a text may say "ўвазе".
            let rest = lower.strip_prefix('ў')?;
            let full = format!("у{rest}");
            if let Some(positions) = self.user.get(&full) {
                return positions.first().and_then(|&p| full.chars().take(p).filter(|&c| is_vowel(c)).count().checked_sub(1));
            }
            // "у" itself is a vowel, "ў" is not.
            look(&full, &full)?.checked_sub(1)
        })?;
        let chars: Vec<char> = word.chars().collect();
        Some(vec![vowel_position(&chars, number)?])
    }

    /// Positions of the stressed letters of a word (no stress marks inside).
    pub fn positions(&self, word: &str) -> Vec<usize> {
        // Neither the dictionaries nor the model know "ґ".
        let word = word.replace('ґ', "г").replace('Ґ', "Г");
        if let Some(positions) = self.known(&word) {
            return positions;
        }
        let lower = word.to_lowercase();
        if lower.chars().filter(|&c| is_vowel(c)).count() < 2 {
            return Vec::new();
        }
        if let Some(positions) = self.guessed.lock().unwrap().get(&lower) {
            return positions.clone();
        }
        let mut positions = Vec::new();
        let mut start = 0;
        for part in lower.split('-') {
            let found = self
                .known(part)
                .or_else(|| self.model.predict(part).map(|(at, _)| vec![at]))
                .unwrap_or_default();
            positions.extend(found.into_iter().map(|at| start + at));
            start += part.chars().count() + 1;
        }
        self.guessed.lock().unwrap().insert(lower, positions.clone());
        positions
    }
}
