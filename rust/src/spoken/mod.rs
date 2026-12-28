//! Written text -> the words that are read aloud: numbers in their case and gender, dates, the time of day, units,
//! abbreviations, acronyms, foreign words and addresses.
//!
//! Port of `web/language/normalize.mjs` of <https://github.com/molind/uholas-tts> (revision 985cfc5, MIT, see
//! LICENSE-uholas). The order of the steps and the patterns are kept, so that new versions are easy to compare.
mod agreement;
mod calendar;
mod gender;
mod markup;
mod numbers;
mod quantities;
mod re;
mod tables;
mod words;

pub use gender::Gender;
pub use markup::read_marked;
use numbers::{compound, digits, noun, NONE};
use quantities::unit;
use re::{all, is, put, re, sub};
use regress::Regex;
use std::collections::HashSet;
use unicode_normalization::UnicodeNormalization;
use words::{catalog_numbers, latin, read_latin, spell, spell_english};

/// Anything but Belarusian letters and punctuation.
fn foreign() -> &'static Regex {
    re!(r#"[^абвгдеёжзійклмнопрстуўфхцчшыьэюяґ\u0301ʼ'’‘“”„«»"(),.?!:;—… \-]+"#, "iu")
}

/// Hyphens that are not inside a word. Unlike upstream, the first part of "двух- і трохпавярховы" keeps its hyphen.
fn dash() -> &'static Regex {
    re!(r"-{2,}|(?<![\p{L}\u0301])-|-(?!\p{L}|[,)]| (?:і|й|ды|або|альбо|ці|а|ні)(?!\p{L}))")
}

fn clean(s: &str) -> String {
    let s = s.replace('–', "—");
    let s = put(re!(r"(?<=[а-яёіў]{3})\/(?=[а-яёіў]{3})", "iu"), &s, " або ");
    let s: String = s
        .chars()
        .map(|c| {
            let mut key = [0; 4];
            let key: &str = c.encode_utf8(&mut key);
            tables::SIGNS.iter().find(|x| x.0 == key).map_or(c.to_string(), |x| format!(" {} ", x.1))
        })
        .collect();
    let s = put(foreign(), &s, " ");
    let s = put(dash(), &s, " — ");
    let s = put(re!(r"\s+"), &s, " ");
    let s = put(re!(r" +([,.?!:;)»…])"), &s, "$1");
    put(re!(r"([«(]) +"), &s, "$1").trim().into()
}

/// A full stop can belong both to an abbreviation and to the sentence.
fn stops(s: &str) -> String {
    sub(
        re!(r#"(?<![\p{L}\p{M}\d])(?:хв|гадз|руб|кап|экз|млн|млрд|інш|г\. *[дп]|\d+ (?:гг?|тыс)|[XIVХІ]+ ст)\.(?= [«"“]?[А-ЯЁІЎA-Z\d])"#),
        s,
        |m| {
            let v = m.all();
            if ["руб.", "гадз.", "хв."].contains(&v) && is(re!(r"^ \d+ (кап|хв|с)(?!\p{L})"), m.after(20))
                || is(re!(r"^\d+ г"), v) && is(re!(r"(?:^|[.!?…] )[УуЎў] $"), m.left(5))
            {
                return v.into();
            }
            format!("{v}.")
        },
    )
}

/// Capitals of the sentences that now begin with another word, and ў after a new vowel. What was written stays.
fn finish(s: &str, source: &str) -> String {
    let mut s = s.to_string();
    if is(re!(r#"[.!?…]["»”)]*(?: |$)"#), &s) {
        let head = re!(r#"(?:^|[.!?…]["»”)]* )["«“(]*([а-яёіў]*)"#);
        let written = all(head, source);
        // Dots of abbreviations may disappear: compare by position only when the heads are as many.
        let aligned = written.len() == all(head, &s).len();
        let unchanged: HashSet<&str> = written.iter().copied().collect();
        let mut i = 0;
        s = sub(head, &s, |m| {
            let (v, w) = (m.all(), m.get(1));
            let keep = if aligned { written[i] == v } else { unchanged.contains(v) };
            i += 1;
            if keep || w.is_empty() {
                return v.into();
            }
            let mut chars = w.chars();
            let first: String = chars.next().into_iter().flat_map(char::to_uppercase).collect();
            v.replacen(w, &(first + chars.as_str()), 1)
        });
    }
    let vowel = re!(r"(?<![\p{L}\u0301])[\p{L}\u0301]*[аеёіоуыэюя]\u0301? у(?!\p{L})");
    let kept: HashSet<&str> = all(vowel, source).into_iter().collect();
    sub(vowel, &s, |m| {
        let v = m.all();
        if kept.contains(v) {
            v.into()
        } else {
            v.trim_end_matches('у').to_string() + "ў"
        }
    })
}

/// Resolve ambiguous signs and suffixes while the digits are still there.
fn numeric_text(s: &str) -> String {
    let s = put(re!(r"(?<!\d)(\d+)-ці +(?=год(?:зь)?дз)"), s, "$1-");
    let s = put(re!(r"км\/гадзін[ау](?!\p{L})", "iu"), &s, "км/г");
    let s = put(re!(r"(\d) (л|кг|г|мл)\/(?=\d)"), &s, "$1 $2 на ");
    let s = put(re!(r"(\d[.,]\d+) (секунд|хвілін|гадзін)(?!\p{L})"), &s, "$1 $2ы");
    let s = sub(re!(r"(?<!\d)\d{1,3}(?: \d{3}(?!\d))+"), &s, |m| m.all().replace(' ', ""));
    let s = sub(
        re!(r"([$€]) *(\d+(?:[.,]\d+)?(?: *[–—-] *\d+(?:[.,]\d+)?)?)( +(?:тыс|млн|млрд)\.?(?!\p{L}))?", "iu"),
        &s,
        |m| {
            let scale = m.opt(3).map_or(String::new(), |scale| format!("{scale} "));
            format!("{}{scale}{}", m.get(2), m.get(1))
        },
    );
    let s = put(re!(r"(?<=\d) *- *(?=\d+ *=)"), &s, " мінус ");
    let s = put(re!(r"(?<![\p{L}\d\-]|\d |\d\))-(?=\d)"), &s, " мінус ");
    let s = sub(
        re!(r"(\d +(?:тыс|млн|млрд)\.?) +(руб\.|км|кг|дол\.|BYN|USD|[$€])(?!\p{L})", "iu"),
        &s,
        |m| {
            let key = m.get(2).to_lowercase().replacen('.', "", 1);
            let root = if key == "дол" { "долар" } else { unit(&key).unwrap_or("") };
            format!("{} {}", m.get(1), noun(root, 5.0, NONE))
        },
    );
    let s = put(re!(r"(\d *× *\d+ *[ксмд]?м)\.$", "iu"), &s, "$1");
    let s = put(re!(r"(?<=\d) *× *(?=\d)(?!\d+ *=)"), &s, " на ");
    let s = put(re!(r"(?<=\d) *\* *(?=\d)"), &s, " × ");
    let s = put(re!(r"(?<=\d [а-яёіў]+)\/(?=\d)", "iu"), &s, ", ");
    let s = put(re!(r"(?<![\p{L}\p{M}])і\/(або|ці)(?!\p{L})"), &s, "і $1");
    let s = sub(
        re!(r"(byn|eur|usd|руб\.?|[$€])\/(кг|г|л|м|км|шт)(?:\.$)?(?!\p{L})", "iu"),
        &s,
        |m| format!("{} за {}", m.get(1), unit(&m.get(2).to_lowercase()).unwrap_or("штуку")),
    );
    let s = calendar::time(&calendar::calendar(&calendar::references(&s)));
    let s = put(re!(r"(?<=\S) +\/ +(?=\S)"), &s, ", ");
    let s = sub(
        re!(r"(?<!\d)(\d+)-(гадов|год(?:зь)?дз|годк|павярх|хвілінн|разов|дзённ|месячн|тыднёв|гадзінн|метров|кіламетров|працэнтн|мясцов|літров|тысячн|мільённ|кватэрн|пакаёв|бальн|старонкав|суткав|ярусн)"),
        &s,
        |m| compound(m.get(1), m.get(2)),
    );
    let s = sub(re!(r"(?<![\p{L}\p{M}])с\. *(?=\d)", "iu"), &s, |m| {
        let many = is(re!(r"^ *\d+ *[–—-]"), &m.text[m.range().end..]);
        if many { "старонкі " } else { "старонка " }.into()
    });
    sub(re!(r"(№ *\d+)([а-яёіў])(?!\p{L})", "iu"), &s, |m| {
        format!("{} {}", m.get(1), spell(&m.get(2).to_uppercase()))
    })
}

/// One line of written text as it is read. `network` tells the gender of nouns; endings alone do without it.
pub fn read(source: &str, network: Option<&Gender>) -> String {
    // Unbroken identifiers beyond the largest scale have no other numeric reading.
    if source.len() >= 13 && source.bytes().all(|b| b.is_ascii_digit()) {
        return digits(source);
    }
    let s = put(re!(r"<\/?(?:a|a_href|strong|em|b|i|span|CodeSwitching)\b[^<>]*>", "i"), source, "");
    let s = s.replace("&amp;", "&");
    let s = put(re!(r"(?<=\p{L})❗\uFE0F?(?=\d|\p{L})"), &s, "! ");
    // A name written twice, «Крысцін Экам (Christine Acham)», is said once.
    let s = sub(
        re!(r"((?:[А-ЯЁІЎ][\p{L}\p{M}ʼ'’\-]+ ){2,3})\(((?:[A-Z][A-Za-z.'’\-]+ ?){2,3})\)"),
        &s,
        |m| {
            let (ours, theirs) = (m.get(1).trim(), m.get(2).trim());
            if ours.split(' ').count() == theirs.split(' ').count() { ours } else { m.all() }.into()
        },
    );
    let s = s.replace("Љу", "Лю").replace("љу", "лю");
    let s: String = s.chars().flat_map(|c| other_letter(c).unwrap_or_else(|| c.to_string()).chars().collect::<Vec<_>>()).collect();
    let s = put(re!(r"(?<=[\p{L}\u0301])‘(?=\p{L})"), &s, "ʼ");
    let s = put(re!(r"(?<![\p{L}\p{M}])(г|вул|пр|пл|кв|д|праф|акад)\.(?=[А-ЯЁІЎ\d])"), &s, "$1. ");
    let s = put(re!(r"^[\t ]*[*•▪◦‣] +", "mu"), &s, "");
    let s = put(re!(r"\s+"), &s, " ");
    // Resolve addresses before their punctuation, phones before digit grouping, and dates before decimals.
    // Keep the case of letters until initials and acronyms are read.
    let s = words::addresses(&s);
    let s = sub(re!(r"(?<!\p{L})(?:[A-Z]\.){2,}"), &s, |m| {
        if m.all() == "N.R.M." {
            "энэрэ́м".into()
        } else {
            spell_english(&m.all().replace('.', ""))
        }
    });
    let s = sub(re!(r"[A-Z]{3,}(?=[а-яёіў])"), &s, |m| latin(m.all()));
    let s = words::mixed(&s);
    let s = put(re!(r"(?<![\p{L}\p{M}\-])([а-яёіў\-]+)\.бел(?!\p{L})", "iu"), &s, "$1 кропка бел");
    let s = put(re!(r"(?<![\p{L}\p{M}])the +(?=beatles(?!\p{L}))", "iu"), &s, "");
    let s = sub(re!(r"(?<![\p{L}\p{M}])[HCNO]+\d[HCNO\d]*(?!\p{L})"), &s, |m| {
        m.all().replace('H', " аш ").replace('C', " цэ ").replace('N', " эн ").replace('O', " о ")
    });
    let s = put(re!(r"(?<![\p{L}\p{M}])X(?=\d)"), &s, "ікс ");
    let s = put(re!(r"(?<=[а-яёіў] )i(?= [а-яёіў])", "iu"), &s, "і");
    // Unlike upstream, a Latin "i" is "і" also at the beginning of a sentence, before a comma and in "сям'i".
    let s = sub(
        re!(r#"(?<![\p{L}\p{M}\d.'’\-])(?<![A-Za-z] )[iI](?=,? [«"“(]?(?!курс|клас|ст\.|стаг|паверс)[А-ЯЁІЎа-яёіў])"#),
        &s,
        |m| if m.all() == "i" { "і" } else { "І" }.into(),
    );
    let s = put(re!(r"(?<=[а-яёіў]['’‘ʼ])i(?!\p{L})", "iu"), &s, "і");
    let s = quantities::quantities(&numeric_text(&catalog_numbers(&quantities::phones(&s))), network);
    let s = words::abbreviations(&words::initials(&s));
    let s = sub(re!(r"wi-fi|e-mail|[a-z]+", "iu"), &s, |m| read_latin(m.all()));
    if s == put(re!(" +"), source, " ") && !is(foreign(), source) && !is(dash(), source) {
        return source.into();
    }
    finish(&clean(&s), source)
}

/// Russian, Ukrainian and Serbian letters, Latin letters with marks, digits of full width.
fn other_letter(c: char) -> Option<String> {
    let plain = match c {
        'Љ' => "Л",
        'љ' => "л",
        'Њ' => "Н",
        'њ' => "н",
        'Ћ' => "Ч",
        'ћ' => "ч",
        'Ј' => "Й",
        'ј' => "й",
        'и' => "і",
        'И' => "І",
        'щ' => "шч",
        'Щ' => "Шч",
        'ъ' | 'Ъ' => "ʼ",
        // Ukrainian letters, which upstream drops.
        'ї' => "і",
        'Ї' => "І",
        'є' => "е",
        'Є' => "Е",
        // Other dashes, which upstream drops.
        '‒' | '―' => "–",
        'ł' => "l",
        'Ł' => "L",
        'ß' => "ss",
        'æ' => "ae",
        'ø' => "o",
        '０'..='９' => return Some((c as u32 - '０' as u32).to_string()),
        _ if !c.is_ascii() && is(re!(r"\p{Script=Latin}"), c.encode_utf8(&mut [0; 4])) => {
            return Some(put(re!(r"\p{M}"), &c.nfd().collect::<String>(), ""));
        }
        _ => return None,
    };
    Some(plain.into())
}
