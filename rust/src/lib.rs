//! Belarusian front end: stress (BelVoice), IPA (BelG2P) and TTS symbols.
//!
//! `dictionary`, `ipa`, `phoneme`, `rules` and `word` are a fork of
//! <https://github.com/idegterov/belg2p-rs> (revision ca5a016).
pub mod dictionary;
pub mod engine;
pub mod frontend;
pub mod ipa;
pub mod normalization;
pub mod phoneme;
pub mod rules;
pub mod spoken;
pub mod stress;
pub mod stress_ml;
pub mod tokens;
pub mod word;

#[cfg(feature = "python")]
mod python;

/// Revision of Belarus/BelG2P whose behaviour the engine reproduces.
pub const UPSTREAM_SHA: &str = "8196723472900fafce8fe44f630e3298eddc0d8b";
