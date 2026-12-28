//! Normalization of a text with `*word*` and `[speed=0.8]...[/speed]` in it.
use super::{
    read,
    re::re,
    Gender,
};

#[derive(Clone, Copy, PartialEq)]
enum Side {
    /// Belongs to the next word.
    Before,
    /// Belongs to the word before.
    After,
}

/// A sign that is no part of the words, and its place in the text without such signs.
struct Sign<'t> {
    at: usize,
    side: Side,
    text: &'t str,
}

/// A word: the characters it takes and its letters alone, to compare.
struct Word {
    start: usize,
    end: usize,
    key: String,
}

fn words(text: &[char]) -> Vec<Word> {
    let mut out: Vec<Word> = Vec::new();
    let mut inside = false;
    for (i, &c) in text.iter().enumerate() {
        if c.is_whitespace() {
            inside = false;
            continue;
        }
        if !inside {
            out.push(Word { start: i, end: i, key: String::new() });
            inside = true;
        }
        if let Some(word) = out.last_mut() {
            word.end = i + 1;
            if c.is_alphanumeric() {
                word.key.extend(c.to_lowercase());
            }
        }
    }
    out
}

/// The words that stayed the same: pairs of places in `a` and `b`, by the longest common subsequence.
fn common(a: &[Word], b: &[Word]) -> Vec<(usize, usize)> {
    let head = a.iter().zip(b).take_while(|(x, y)| x.key == y.key).count();
    let (a, b) = (&a[head..], &b[head..]);
    let tail = a.iter().rev().zip(b.iter().rev()).take_while(|(x, y)| x.key == y.key).count();
    let (n, m) = (a.len() - tail, b.len() - tail);
    let mut out: Vec<(usize, usize)> = (0..head).map(|i| (i, i)).collect();
    // A text of thousands of words between the first and the last change: only its ends are aligned.
    if n * m <= 10_000_000 {
        let width = m + 1;
        let mut length = vec![0u32; (n + 1) * width];
        for i in (0..n).rev() {
            for j in (0..m).rev() {
                length[i * width + j] = if a[i].key == b[j].key {
                    length[(i + 1) * width + j + 1] + 1
                } else {
                    length[(i + 1) * width + j].max(length[i * width + j + 1])
                };
            }
        }
        let (mut i, mut j) = (0, 0);
        while i < n && j < m {
            if a[i].key == b[j].key {
                out.push((head + i, head + j));
                i += 1;
                j += 1;
            } else if length[(i + 1) * width + j] >= length[i * width + j + 1] {
                i += 1;
            } else {
                j += 1;
            }
        }
    }
    out.extend((0..tail).map(|k| (head + n + k, head + m + k)));
    out
}

/// Split a line into its words and its signs; "|" between the roots of a word is one too. Stars that do not embrace something are no signs: "2*3*4".
fn take_signs(line: &str) -> (String, Vec<Sign<'_>>) {
    let signs = re!(r"\[(?:speed=[0-9]*\.?[0-9]+|\/speed)\]|\uE000|(?<=[\p{L}\p{M}])\|(?=\p{L})|(?<![\p{N}*])\*(?=[^\s*][^*]*\*(?![\p{N}*]))|(?<=[^\s*])\*(?![\p{N}*])", "iu");
    let (mut plain, mut out, mut open) = (String::new(), Vec::<Sign>::new(), false);
    let (mut done, mut count) = (0, 0);
    for m in signs.find_iter(line) {
        let text = &line[m.range()];
        if text == "*" {
            // The closing star is looked for after its opening one, so they come in pairs.
            let next = line[m.end()..].chars().next();
            let opens = !open && next.is_some_and(|c| !c.is_whitespace()) && closes(&line[m.end()..]);
            if !opens && !open {
                continue;
            }
            open = opens;
        }
        plain.push_str(&line[done..m.start()]);
        count += line[done..m.start()].chars().count();
        done = m.end();
        let after = text == "*" && !open || text.starts_with("[/");
        out.push(Sign { at: count, side: if after { Side::After } else { Side::Before }, text });
    }
    plain.push_str(&line[done..]);
    (plain, out)
}

fn closes(rest: &str) -> bool {
    super::re::is(re!(r"^[^*]*[^\s*]\*(?![\p{N}*])"), rest)
}

/// The place in the text `after` for a sign that stood in the text `before`.
struct Places {
    before: Vec<char>,
    after: Vec<char>,
    a: Vec<Word>,
    b: Vec<Word>,
    same: Vec<(usize, usize)>,
}

impl Places {
    fn new(before: &str, after: &str) -> Self {
        let (before, after): (Vec<char>, Vec<char>) = (before.chars().collect(), after.chars().collect());
        let (a, b) = (words(&before), words(&after));
        let same = common(&a, &b);
        Self { before, after, a, b, same }
    }

    fn find(&self, at: usize, side: Side) -> usize {
        let word = match side {
            Side::Before => self.a.iter().position(|w| w.end > at),
            Side::After => self.a.iter().rposition(|w| w.start < at),
        };
        let Some(i) = word else {
            return if side == Side::Before { self.after.len() } else { 0 };
        };
        let letter = |c: &char| c.is_alphanumeric() || *c == '\u{301}';
        if let Ok(k) = self.same.binary_search_by_key(&i, |x| x.0) {
            let (from, to) = (&self.a[i], &self.b[self.same[k].1]);
            let (old, new) = (&self.before[from.start..from.end], &self.after[to.start..to.end]);
            // Signs of quotation and punctuation around a word may have changed: count from its letters.
            let first = |w: &[char]| w.iter().position(letter).unwrap_or(0) as isize;
            let inside = (at.max(from.start) - from.start).min(old.len()) as isize;
            let place = match side {
                Side::Before => first(new) + inside - first(old),
                Side::After => {
                    let last = |w: &[char]| w.iter().rposition(letter).map_or(w.len(), |p| p + 1) as isize;
                    last(new) + inside - last(old)
                }
            };
            return to.start + place.clamp(0, new.len() as isize) as usize;
        }
        // Rewritten words: the sign keeps its share of them.
        let next = self.same.partition_point(|x| x.0 < i);
        let (i0, j0) = if next > 0 { (self.same[next - 1].0 + 1, self.same[next - 1].1 + 1) } else { (0, 0) };
        let (i1, j1) = self.same.get(next).copied().unwrap_or((self.a.len(), self.b.len()));
        let (n, m) = (i1 - i0, j1 - j0);
        match side {
            Side::Before => match self.b.get(j0 + (i - i0) * m / n) {
                Some(w) => w.start + self.after[w.start..w.end].iter().position(letter).unwrap_or(0),
                None => self.after.len(),
            },
            Side::After => match (j0 + ((i + 1 - i0) * m).div_ceil(n)).checked_sub(1) {
                Some(j) => {
                    let w = &self.b[j];
                    w.start + self.after[w.start..w.end].iter().rposition(letter).map_or(w.end - w.start, |p| p + 1)
                }
                None => 0,
            },
        }
    }
}

/// [`read`] for every line, with the signs of logical stress and speed around the same words as before.
pub fn read_marked(text: &str, network: Option<&Gender>) -> String {
    text.split('\n').map(|line| read_line(line, network)).collect::<Vec<_>>().join("\n")
}

fn read_line(line: &str, network: Option<&Gender>) -> String {
    let (plain, signs) = take_signs(line);
    let spoken = read(&plain, network);
    if signs.is_empty() {
        return spoken;
    }
    if spoken == plain {
        return line.into();
    }
    let places = Places::new(&plain, &spoken);
    let mut at = 0;
    let mut placed: Vec<(usize, &str)> = Vec::with_capacity(signs.len());
    let mut opened = None;
    for sign in &signs {
        at = places.find(sign.at, sign.side).max(at);
        if sign.text == "|" {
            // In a rewritten word there are no such roots.
            let letter = |c: Option<&char>| c.is_some_and(|c| c.is_alphabetic() || *c == '\u{301}');
            if !(at > 0 && letter(places.after.get(at - 1)) && letter(places.after.get(at))) {
                continue;
            }
        }
        if sign.text == "*" {
            match opened.take() {
                None => opened = Some(placed.len()),
                // Two starred words became one: the second pair would be empty.
                Some(k) if placed.get(k).is_some_and(|x| x.0 >= at) => {
                    placed.remove(k);
                    continue;
                }
                Some(_) => {}
            }
        }
        placed.push((at, sign.text));
    }
    let mut out = String::with_capacity(line.len());
    let mut done = 0;
    for (at, text) in placed {
        out.extend(&places.after[done..at]);
        out.push_str(text);
        done = at;
    }
    out.extend(&places.after[done..]);
    out
}
