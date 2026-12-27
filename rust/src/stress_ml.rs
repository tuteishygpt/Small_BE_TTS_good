//! Inference of BelVoice StressML: a character Transformer that picks the stressed vowel.
//! Same arithmetic as `StressML_model.py` for one word without padding.
use matrixmultiply::sgemm;
use std::collections::HashMap;

const HEADS: usize = 8;
const NORM_EPS: f32 = 1e-5;
const UNKNOWN: usize = 1;

struct Linear {
    weight: Vec<f32>,
    bias: Vec<f32>,
}
struct Norm {
    weight: Vec<f32>,
    bias: Vec<f32>,
}
struct Layer {
    norm1: Norm,
    projection: Linear,
    attention_out: Linear,
    norm2: Norm,
    wide: Linear,
    narrow: Linear,
}
pub struct StressMl {
    ids: HashMap<char, usize>,
    max_len: usize,
    width: usize,
    embedding: Vec<f32>,
    from_start: Vec<f32>,
    from_end: Vec<f32>,
    layers: Vec<Layer>,
    pointer: Linear,
}

/// `a` (m x k) times `b` (k x n); `transposed` reads `b` as n x k.
fn multiply(m: usize, k: usize, n: usize, a: &[f32], b: &[f32], transposed: bool) -> Vec<f32> {
    assert!(a.len() == m * k && b.len() == k * n);
    let mut out = vec![0.0; m * n];
    let (row, column) = if transposed { (1, k) } else { (n, 1) };
    // SAFETY: the lengths checked above cover every index the strides reach.
    unsafe {
        sgemm(
            m, k, n, 1.0,
            a.as_ptr(), k as isize, 1,
            b.as_ptr(), row as isize, column as isize,
            0.0,
            out.as_mut_ptr(), n as isize, 1,
        );
    }
    out
}
impl Linear {
    fn apply(&self, x: &[f32], width: usize) -> Vec<f32> {
        let size = self.bias.len();
        let mut out = multiply(x.len() / width, width, size, x, &self.weight, true);
        for row in out.chunks_exact_mut(size) {
            row.iter_mut().zip(&self.bias).for_each(|(v, b)| *v += b);
        }
        out
    }
}
impl Norm {
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let size = self.bias.len();
        let mut out = x.to_vec();
        for row in out.chunks_exact_mut(size) {
            let mean = row.iter().sum::<f32>() / size as f32;
            let variance = row.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / size as f32;
            let scale = 1.0 / (variance + NORM_EPS).sqrt();
            for ((v, w), b) in row.iter_mut().zip(&self.weight).zip(&self.bias) {
                *v = (*v - mean) * scale * w + b;
            }
        }
        out
    }
}
fn softmax(row: &mut [f32]) {
    let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    row.iter_mut().for_each(|v| *v = (*v - top).exp());
    let sum: f32 = row.iter().sum();
    row.iter_mut().for_each(|v| *v /= sum);
}
fn add(x: &mut [f32], y: &[f32]) {
    x.iter_mut().zip(y).for_each(|(a, b)| *a += b);
}

pub fn is_vowel(c: char) -> bool {
    "аеёіоуыэюя".contains(c)
}

impl StressMl {
    pub fn load(safetensors: &[u8], config: &str) -> Result<Self, String> {
        let error = |e: &dyn std::fmt::Display| format!("StressML: {e}");
        let config: serde_json::Value = serde_json::from_str(config).map_err(|e| error(&e))?;
        let number = |key: &str| {
            config[key].as_u64().map(|v| v as usize).ok_or_else(|| format!("StressML: no {key}"))
        };
        let (width, count, max_len) = (number("d_model")?, number("n_layers")?, number("max_len")?);
        if number("n_heads")? != HEADS || width % HEADS != 0 {
            return Err("StressML: unexpected number of heads".into());
        }
        let ids = config["char2id"]
            .as_object()
            .ok_or("StressML: no char2id")?
            .iter()
            .filter_map(|(k, v)| Some((k.chars().next()?, v.as_u64()? as usize)))
            .collect();

        let size = safetensors
            .get(..8)
            .map(|b| u64::from_le_bytes(b.try_into().unwrap()) as usize)
            .ok_or("StressML: truncated weights")?;
        let header = safetensors.get(8..8 + size).ok_or("StressML: truncated header")?;
        let header: serde_json::Value = serde_json::from_slice(header).map_err(|e| error(&e))?;
        let data = &safetensors[8 + size..];
        let tensor = |name: &str, length: usize| -> Result<Vec<f32>, String> {
            let entry = &header[name];
            if entry["dtype"] != "F32" {
                return Err(format!("StressML: {name} is missing or not F32"));
            }
            let offset = |i: usize| entry["data_offsets"][i].as_u64().map(|v| v as usize);
            let bytes = offset(0)
                .zip(offset(1))
                .and_then(|(a, b)| data.get(a..b))
                .filter(|b| b.len() == length * 4)
                .ok_or_else(|| format!("StressML: wrong size of {name}"))?;
            Ok(bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())
        };
        let linear = |weight: String, bias: String, from: usize, to: usize| -> Result<Linear, String> {
            Ok(Linear { weight: tensor(&weight, from * to)?, bias: tensor(&bias, to)? })
        };
        let plain = |name: String, from, to| linear(format!("{name}.weight"), format!("{name}.bias"), from, to);
        let norm = |name: String| -> Result<Norm, String> {
            Ok(Norm {
                weight: tensor(&format!("{name}.weight"), width)?,
                bias: tensor(&format!("{name}.bias"), width)?,
            })
        };
        let layers = (0..count)
            .map(|i| {
                let p = format!("encoder.layers.{i}");
                Ok(Layer {
                    norm1: norm(format!("{p}.norm1"))?,
                    projection: linear(
                        format!("{p}.self_attn.in_proj_weight"),
                        format!("{p}.self_attn.in_proj_bias"),
                        width,
                        3 * width,
                    )?,
                    attention_out: plain(format!("{p}.self_attn.out_proj"), width, width)?,
                    norm2: norm(format!("{p}.norm2"))?,
                    wide: plain(format!("{p}.linear1"), width, 4 * width)?,
                    narrow: plain(format!("{p}.linear2"), 4 * width, width)?,
                })
            })
            .collect::<Result<_, String>>()?;
        Ok(Self {
            ids,
            max_len,
            width,
            embedding: tensor("emb.weight", number("vocab_size")? * width)?,
            from_start: tensor("pos_fwd.weight", max_len * width)?,
            from_end: tensor("pos_rev.weight", max_len * width)?,
            layers,
            pointer: plain("pointer".into(), width, 1)?,
        })
    }

    fn attention(&self, layer: &Layer, x: &[f32], length: usize) -> Vec<f32> {
        let (width, head) = (self.width, self.width / HEADS);
        let mixed = layer.projection.apply(x, width);
        let mut joined = vec![0.0; length * width];
        for h in 0..HEADS {
            let part = |which: usize| -> Vec<f32> {
                let from = which * width + h * head;
                mixed.chunks_exact(3 * width).flat_map(|row| row[from..from + head].iter().copied()).collect()
            };
            let mut weights = multiply(length, head, length, &part(0), &part(1), true);
            let scale = 1.0 / (head as f32).sqrt();
            for row in weights.chunks_exact_mut(length) {
                row.iter_mut().for_each(|v| *v *= scale);
                softmax(row);
            }
            let out = multiply(length, length, head, &weights, &part(2), false);
            for (to, from) in joined.chunks_exact_mut(width).zip(out.chunks_exact(head)) {
                to[h * head..(h + 1) * head].copy_from_slice(from);
            }
        }
        layer.attention_out.apply(&joined, width)
    }

    /// Character index of the stressed vowel in a word without hyphens, and the confidence.
    pub fn predict(&self, word: &str) -> Option<(usize, f32)> {
        let all: Vec<char> = word.to_lowercase().chars().collect();
        let mut vowels = (0..all.len()).filter(|&i| is_vowel(all[i]));
        let first = vowels.next()?;
        if vowels.next().is_none() {
            return Some((first, 1.0));
        }
        let skipped = all.len().saturating_sub(self.max_len);
        let chars = &all[skipped..];
        let (length, width) = (chars.len(), self.width);
        let mut x = Vec::with_capacity(length * width);
        for (i, c) in chars.iter().enumerate() {
            let row = |table: &[f32], at: usize| table[at * width..(at + 1) * width].to_vec();
            let mut sum = row(&self.embedding, self.ids.get(c).copied().unwrap_or(UNKNOWN));
            add(&mut sum, &row(&self.from_start, i));
            add(&mut sum, &row(&self.from_end, length - 1 - i));
            x.extend(sum);
        }
        for layer in &self.layers {
            let attended = self.attention(layer, &layer.norm1.apply(&x), length);
            add(&mut x, &attended);
            let mut wide = layer.wide.apply(&layer.norm2.apply(&x), width);
            for v in &mut wide {
                *v *= 0.5 * (1.0 + libm::erff(*v * std::f32::consts::FRAC_1_SQRT_2));
            }
            add(&mut x, &layer.narrow.apply(&wide, 4 * width));
        }
        let scores = self.pointer.apply(&x, width);
        let places: Vec<usize> = (0..length).filter(|&i| is_vowel(chars[i])).collect();
        let mut chances: Vec<f32> = places.iter().map(|&i| scores[i]).collect();
        softmax(&mut chances);
        let mut best = 0;
        for i in 1..chances.len() {
            if chances[i] > chances[best] {
                best = i;
            }
        }
        Some((places.get(best)? + skipped, chances[best]))
    }
}
