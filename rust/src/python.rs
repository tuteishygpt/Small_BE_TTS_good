//! Python module `be_phonemizer`.
use crate::{frontend, tokens};
use pyo3::{exceptions::PyValueError, prelude::*};

#[pyclass(frozen, get_all)]
struct Phonemes {
    ids: Vec<usize>,
    stress: Vec<u8>,
    unknown: Vec<String>,
    marks: Vec<usize>,
    focus: Option<Vec<u8>>,
    stressed: String,
    ipa: String,
}

#[pyclass(frozen)]
struct Frontend(frontend::Frontend);

#[pymethods]
impl Frontend {
    /// `words`: extra words with marked stress, they win over the dictionaries.
    #[new]
    #[pyo3(signature = (words = Vec::new()))]
    fn new(words: Vec<String>) -> PyResult<Self> {
        let mut inner = frontend::Frontend::new().map_err(PyValueError::new_err)?;
        for word in &words {
            inner
                .stress_mut()
                .add_word(word)
                .map_err(PyValueError::new_err)?;
        }
        Ok(Self(inner))
    }

    /// Text with stress marks (U+0301).
    fn stress(&self, py: Python<'_>, text: &str) -> String {
        py.detach(|| self.0.stressed(text))
    }

    /// Why the text has to be written out in words first: (reason, piece of the text) or None.
    fn needs_normalization(&self, py: Python<'_>, text: &str) -> Option<(&'static str, String)> {
        py.detach(|| self.0.needs_normalization(text))
            .map(|(reason, piece)| (reason.name(), piece))
    }

    /// IPA in the notation of BelG2P.
    fn ipa(&self, py: Python<'_>, text: &str) -> PyResult<String> {
        py.detach(|| self.0.ipa(text))
            .map_err(PyValueError::new_err)
    }

    /// Symbols for the acoustic model; `focus` turns on `*word*` markup.
    #[pyo3(signature = (text, focus = false))]
    fn phonemize(&self, py: Python<'_>, text: &str, focus: bool) -> PyResult<Phonemes> {
        let p = py
            .detach(|| self.0.phonemize(text, focus))
            .map_err(PyValueError::new_err)?;
        Ok(Phonemes {
            ids: p.tokens.ids,
            stress: p.tokens.stress,
            unknown: p.tokens.unknown.iter().map(char::to_string).collect(),
            marks: p.marks,
            focus: p.focus,
            stressed: p.stressed,
            ipa: p.ipa,
        })
    }

    /// StressML alone: (index of the stressed letter, confidence).
    fn guess_stress(&self, word: &str) -> Option<(usize, f32)> {
        self.0.stress().model().predict(word)
    }
}

/// Symbols of a ready IPA string: (ids, stress, unknown characters).
#[pyfunction]
fn tokenize_ipa(ipa: &str) -> (Vec<usize>, Vec<u8>, Vec<String>) {
    let t = tokens::tokenize([(ipa, (0, 0, 0))]);
    (
        t.ids,
        t.stress,
        t.unknown.iter().map(char::to_string).collect(),
    )
}

/// The symbol inventory in the order of ids.
#[pyfunction]
fn symbols() -> Vec<&'static str> {
    tokens::symbols().to_vec()
}

#[pymodule]
fn be_phonemizer(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("MARK", frontend::MARK.to_string())?;
    m.add("UPSTREAM_SHA", crate::UPSTREAM_SHA)?;
    m.add_class::<Frontend>()?;
    m.add_class::<Phonemes>()?;
    m.add_function(wrap_pyfunction!(tokenize_ipa, m)?)?;
    m.add_function(wrap_pyfunction!(symbols, m)?)
}
