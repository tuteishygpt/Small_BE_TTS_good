//! JavaScript-style regular expressions: the patterns of uholas-tts are used as they are.
use regress::{Match, Regex};
use std::ops::Range;

pub fn compile(pattern: &str, flags: &str) -> Regex {
    Regex::with_flags(pattern, flags).unwrap_or_else(|e| panic!("{pattern}: {e}"))
}

/// A regular expression compiled once: `re!("pattern")` or `re!("pattern", "iu")`.
macro_rules! re {
    ($pattern:expr) => {
        re!($pattern, "u")
    };
    ($pattern:expr, $flags:expr) => {{
        static RE: std::sync::LazyLock<regress::Regex> =
            std::sync::LazyLock::new(|| $crate::spoken::re::compile(&$pattern, $flags));
        &*RE
    }};
}
pub(crate) use re;

/// One match in `text`.
pub struct Found<'t> {
    pub text: &'t str,
    m: Match,
}

impl<'t> Found<'t> {
    /// A group, "" when it took no part.
    pub fn get(&self, group: usize) -> &'t str {
        self.opt(group).unwrap_or("")
    }
    pub fn opt(&self, group: usize) -> Option<&'t str> {
        self.m.group(group).map(|r| &self.text[r])
    }
    pub fn all(&self) -> &'t str {
        &self.text[self.range()]
    }
    pub fn range(&self) -> Range<usize> {
        self.m.range()
    }
    /// The word before the match, see [`before`].
    pub fn before(&self) -> String {
        before(self.text, self.range().start)
    }
    /// Up to `n` characters after the match.
    pub fn after(&self, n: usize) -> &'t str {
        ahead(self.text, self.range().end, n)
    }
    /// Up to `n` characters before the match.
    pub fn left(&self, n: usize) -> &'t str {
        back(self.text, self.range().start, n)
    }
}

pub fn is(re: &Regex, text: &str) -> bool {
    re.find(text).is_some()
}

pub fn find<'t>(re: &Regex, text: &'t str) -> Option<Found<'t>> {
    re.find(text).map(|m| Found { text, m })
}

pub fn all<'t>(re: &Regex, text: &'t str) -> Vec<&'t str> {
    re.find_iter(text).map(|m| &text[m.range()]).collect()
}

/// Replace every match with the answer of `f`.
pub fn sub<'t>(re: &Regex, text: &'t str, mut f: impl FnMut(&Found<'t>) -> String) -> String {
    let mut out = String::with_capacity(text.len() + 16);
    let mut done = 0;
    for m in re.find_iter(text) {
        let found = Found { text, m };
        out.push_str(&text[done..found.range().start]);
        out.push_str(&f(&found));
        done = found.range().end;
    }
    out.push_str(&text[done..]);
    out
}

/// Replace every match with `to`, where `$1`...`$9` stand for the groups.
pub fn put(re: &Regex, text: &str, to: &str) -> String {
    sub(re, text, |m| {
        let mut out = String::new();
        let mut chars = to.chars().peekable();
        while let Some(c) = chars.next() {
            match chars.peek().and_then(|d| d.to_digit(10)) {
                Some(group) if c == '$' => {
                    chars.next();
                    out.push_str(m.get(group as usize));
                }
                _ => out.push(c),
            }
        }
        out
    })
}

/// Up to `n` characters before the byte `at`.
pub fn back(text: &str, at: usize, n: usize) -> &str {
    let start = text[..at].char_indices().rev().take(n).last().map_or(at, |(i, _)| i);
    &text[start..at]
}

/// Up to `n` characters from the byte `at`.
pub fn ahead(text: &str, at: usize, n: usize) -> &str {
    let end = text[at..].char_indices().nth(n).map_or(text.len(), |(i, _)| at + i);
    &text[at..end]
}

/// The word right before the byte `at`, in small letters, without a minus between them.
pub fn before(text: &str, at: usize) -> String {
    let left = put(re!(r"(?:мінус|[+−]) *$"), back(text, at, 32), "").replace('\u{301}', "").to_lowercase();
    find(re!(r"(?<!\p{L})(?:[уў] памеры|на (?:вышыні|адлеглась?ці)|[а-яёіў]+)(?=\s*$)"), &left)
        .map_or(String::new(), |m| m.all().into())
}
