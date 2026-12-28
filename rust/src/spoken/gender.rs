//! A small network that tells the gender of a noun from its letters (`words.mjs` and `gender.bin` of uholas-tts).
use serde_json::Value;
use std::{collections::HashMap, sync::OnceLock};

struct Layer {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

struct Block {
    norm: Layer,
    wide: Layer,
    back: Layer,
}

pub struct Gender {
    width: usize,
    letters: Vec<char>,
    letter: Vec<f32>,
    start: Vec<f32>,
    end: Vec<f32>,
    blocks: Vec<Block>,
    norm: Layer,
    out: Layer,
}

/// One spelling for a word: small letters, one apostrophe, no ґ, no soft sign of assimilation, у for the first ў.
fn plain(word: &str) -> Vec<char> {
    let word: Vec<char> = word
        .to_lowercase()
        .chars()
        .filter(|&c| c != '\u{301}')
        .map(|c| match c {
            '’' | 'ʼ' => '\'',
            'ґ' => 'г',
            c => c,
        })
        .collect();
    let mut out = Vec::with_capacity(word.len());
    for (i, &c) in word.iter().enumerate() {
        let before = if i > 0 { word[i - 1] } else { ' ' };
        let after = word.get(i + 1).copied().unwrap_or(' ');
        if c == 'ь' && "сзцнл".contains(before) && "бвгджзклмнпрстфхцчш".contains(after) {
            continue;
        }
        out.push(if c == 'ь' && "сзцн".contains(before) && "яеёюі".contains(after) { '\'' } else { c });
    }
    if out.first() == Some(&'ў') {
        out[0] = 'у';
    }
    out
}

fn gelu(x: f64) -> f64 {
    0.5 * x * libm::erfc(-x * std::f64::consts::FRAC_1_SQRT_2)
}

impl Gender {
    pub fn get() -> &'static Self {
        static MODEL: OnceLock<Gender> = OnceLock::new();
        MODEL.get_or_init(|| Self::load(include_bytes!("../../data/gender.bin")).expect("gender.bin is valid"))
    }

    /// A line of JSON, then the tensors: floats, or rows of small integers with a scale for every row.
    fn load(bytes: &[u8]) -> Option<Self> {
        let line = bytes.iter().position(|&b| b == b'\n')?;
        let head: Value = serde_json::from_slice(&bytes[..line]).ok()?;
        let mut at = line + 1;
        let floats = |count: usize, at: &mut usize| -> Option<Vec<f32>> {
            let raw = bytes.get(*at..*at + 4 * count)?;
            *at += 4 * count;
            Some(raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
        };
        let mut tensors = HashMap::new();
        for tensor in head["tensors"].as_array()? {
            let shape: Vec<usize> = tensor[1].as_array()?.iter().map(|n| n.as_u64().unwrap_or(0) as usize).collect();
            let (count, bits) = (shape.iter().product::<usize>(), tensor[2].as_u64()? as usize);
            let values = if bits == 32 {
                floats(count, &mut at)?
            } else {
                let scale = floats(shape[0], &mut at)?;
                let packed = &bytes[at..];
                at += (count * bits).div_ceil(8);
                let byte = |i: usize| i32::from(packed.get(i).copied().unwrap_or(0));
                (0..count)
                    .map(|i| {
                        let bit = i * bits;
                        let value = (byte(bit / 8) | byte(bit / 8 + 1) << 8) >> (bit % 8);
                        let shift = 32 - bits as u32;
                        scale[i / (count / shape[0])] * ((value << shift) >> shift) as f32
                    })
                    .collect()
            };
            tensors.insert(tensor[0].as_str()?.to_string(), values);
        }
        let mut layer = |name: &str| {
            Some(Layer {
                weight: tensors.remove(&format!("{name}.weight"))?,
                bias: tensors.remove(&format!("{name}.bias"))?,
            })
        };
        let blocks = (0..head["layers"].as_u64()?)
            .map(|i| {
                Some(Block {
                    norm: layer(&format!("blocks.{i}.norm"))?,
                    wide: layer(&format!("blocks.{i}.wide"))?,
                    back: layer(&format!("blocks.{i}.back"))?,
                })
            })
            .collect::<Option<_>>()?;
        let (norm, out) = (layer("norm")?, layer("out")?);
        Some(Self {
            width: head["width"].as_u64()? as usize,
            letters: head["letters"].as_str()?.chars().collect(),
            letter: tensors.remove("letter.weight")?,
            start: tensors.remove("start.weight")?,
            end: tensors.remove("end.weight")?,
            blocks,
            norm,
            out,
        })
    }

    fn normalize(&self, x: &[f32], layer: &Layer) -> Vec<f32> {
        x.chunks_exact(self.width)
            .flat_map(|row| {
                let n = self.width as f64;
                let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
                let spread = row.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>() / n;
                let scale = 1.0 / (spread + 1e-5).sqrt();
                row.iter().zip(&layer.weight).zip(&layer.bias).map(move |((&v, &w), &b)| {
                    ((f64::from(v) - mean) * scale * f64::from(w) + f64::from(b)) as f32
                })
            })
            .collect()
    }

    /// 'm', 'f' or 'n'; none for a word with foreign letters.
    pub fn guess(&self, word: &str, plural: bool) -> Option<char> {
        if word.is_empty() {
            return None;
        }
        let word: Vec<char> = plural.then_some('-').into_iter().chain(plain(word).into_iter().take(31)).collect();
        let ids: Vec<usize> = word.iter().map(|c| self.letters.iter().position(|l| l == c)).collect::<Option<_>>()?;
        let (count, width) = (ids.len(), self.width);
        let mut x: Vec<f32> = (0..count * width)
            .map(|at| {
                let (t, i) = (at / width, at % width);
                (f64::from(self.letter[ids[t] * width + i])
                    + f64::from(self.start[t * width + i])
                    + f64::from(self.end[(count - t).min(32) * width + i])) as f32
            })
            .collect();
        for block in &self.blocks {
            let mut h = multiply(&self.normalize(&x, &block.norm), count, &block.wide, width);
            h.iter_mut().for_each(|v| *v = gelu(f64::from(*v)) as f32);
            let back = multiply(&h, count, &block.back, 2 * width);
            x.iter_mut().zip(back).for_each(|(v, b)| *v += b);
        }
        let score = multiply(&self.normalize(&x, &self.norm), count, &self.out, width);
        let last = &score[score.len() - 3..];
        let best = (0..3).fold(0, |best, i| if last[i] > last[best] { i } else { best });
        Some(['m', 'f', 'n'][best])
    }
}

/// Every output sees some neighbouring letters. Weights: [outputs, reach, inputs].
fn multiply(x: &[f32], count: usize, layer: &Layer, inputs: usize) -> Vec<f32> {
    let outputs = layer.bias.len();
    let span = layer.weight.len() / outputs;
    let half = (span / inputs - 1) / 2 * inputs;
    let mut y = Vec::with_capacity(count * outputs);
    for t in 0..count {
        let first = half.saturating_sub(t * inputs);
        let last = span.min((count - t) * inputs + half);
        let seen = &x[t * inputs + first - half..t * inputs + last - half];
        for (weights, bias) in layer.weight.chunks_exact(span).zip(&layer.bias) {
            let sum: f64 = weights[first..last].iter().zip(seen).map(|(&w, &v)| f64::from(w) * f64::from(v)).sum();
            y.push((sum + f64::from(*bias)) as f32);
        }
    }
    y
}
