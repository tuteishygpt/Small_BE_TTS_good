//! Numbers with units, fractions and ranges; telephone numbers.
use super::{
    agreement::{agreement, case, case_after},
    gender::Gender,
    numbers::{count, digits, is_feminine, is_half, measure, noun, number, ordinal, ordinal_of, value, NONE},
    re::{find, is, put, re, sub, Found},
    tables::*,
};

pub fn unit(name: &str) -> Option<&'static str> {
    UNITS.iter().find(|x| x.0 == name).map(|x| x.1)
}

/// A range shares the final noun.
pub fn range(a: &str, b: &str) -> String {
    let join = if a.contains(' ') || b.contains(' ') { " — " } else { "-" };
    format!("{a}{join}{b}")
}

fn distance(metres: u64, case: char) -> String {
    if metres == 1500 {
        return "паўтара кіламетра".into();
    }
    if metres < 1000 {
        return measure(&metres.to_string(), "метр", case);
    }
    let tail = metres % 1000;
    let rest = if tail != 0 { " ".to_string() + &measure(&tail.to_string(), "метр", case) } else { String::new() };
    measure(&(metres / 1000).to_string(), "кіламетр", case) + &rest
}

fn fraction_end(a: &str, case: char) -> &'static str {
    let k = count(value(a));
    match case {
        'a' if k == 0 => "ую",
        'a' | NONE => ["ая", "ыя", "ых"][k],
        _ if k == 0 => "ай",
        'i' => "ымі",
        'd' => "ым",
        _ => "ых",
    }
}

fn fraction(a: &str, b: &str, case: char) -> String {
    format!("{} {}", number(a, 'f', case), ordinal(b, fraction_end(a, case)))
}

/// "0,5 л", "1/4 фіналу"
fn halves(s: &str) -> String {
    let s = sub(re!(r"(?<![\d.,/])(?:0[.,]50*|1\/2) *(шклянкі|літра|кілаграма|гадзіны|л|кг)(?!\p{L})", "iu"), s, |m| {
        let word = match m.get(1).to_lowercase().as_str() {
            "л" => "літра",
            "кг" => "кілаграма",
            _ => m.get(1),
        };
        format!("паў{word}")
    });
    // The word before is looked up in the text as it was.
    let was = s.clone();
    sub(re!(r"(?<![\d.,/])1\/([24]) фіналу(?!\p{L})", "iu"), &was, |m| {
        match (m.get(1), case_after(&m.before()) == 'g') {
            ("2", true) => "паўфіналу",
            ("2", _) => "паўфінал",
            (_, true) => "чвэрці фіналу",
            _ => "чвэрць фіналу",
        }
        .into()
    })
}

/// The number `a`, with the decimals or the denominator `f`, and with the unit `u`; "" for none.
pub fn amount(a: &str, f: &str, u: &str, case: char, gender: char, slash: bool) -> String {
    let with = |text: String, n: f64, case: char| if u.is_empty() { text } else { text + " " + &noun(u, n, case) };
    if f.is_empty() && u.is_empty() && a.len() > 1 && a.starts_with('0') {
        return digits(a);
    }
    if a.len() > 12 || f.len() > 12 {
        let tail = if f.is_empty() { String::new() } else { " коска ".to_string() + &digits(f) };
        return with(digits(a) + &tail, 5.0, NONE);
    }
    if slash {
        return with(fraction(a, f, case), 1.0, 'g');
    }
    if f.is_empty() {
        return if u.is_empty() { number(a, gender, case) } else { measure(a, u, case) };
    }
    if ["долар", "еўра", "руб"].contains(&u) && f.len() <= 2 {
        let cents = format!("{f:0<2}");
        let tail = if value(&cents) == 0.0 {
            String::new()
        } else {
            " ".to_string() + &measure(&value(&cents).to_string(), if u == "руб" { "капеек" } else { "цэнт" }, case)
        };
        return measure(a, u, case) + &tail;
    }
    if is_half(f) && HALF_UNITS.contains(&u) && value(a) != 0.0 {
        if value(a) == 1.0 {
            return (if is_feminine(u) { "паўтары " } else { "паўтара " }).to_string() + &noun(u, 1.0, 'g');
        }
        return with(number(a, gender, case) + " з паловай", value(a), case);
    }
    let tail = if f.len() < 10 {
        let end = fraction_end(f, case);
        format!("{} {}", number(f, 'f', case), ordinal_of(10u64.pow(f.len() as u32), end))
    } else {
        digits(f)
    };
    with(format!("{} цэл{} і {tail}", number(a, 'f', case), fraction_end(a, case)), 1.0, 'g')
}

const QUANTITY: &str = r"(\d+)(?:([.,/])(\d+))?(?: *[–—-] *(\d+)(?:([.,/])(\d+))?)?(?: *(°(?: *[cсf](?!\p{L}))?|[%$€]|(?:км\/г|м\/с|[ксмд]?м[²³]?|мг|кг|г|мл|л|га|[гмк]б|хв\.?|с|гадз\.?|тыс\.?|млн\.?|млрд\.?|экз\.?|руб\.?|кап\.?|byn|eur|usd)(?![\p{L}\d])))?";

/// Does the number at the start of `text` have a unit?
pub fn unit_after(text: &str) -> bool {
    find(re!(format!("^{QUANTITY}"), "iu"), text).is_some_and(|m| !m.get(7).is_empty())
}

pub fn quantities(s: &str, network: Option<&Gender>) -> String {
    let s = halves(s);
    let s = put(re!(r"(\d) +кв\. *([ксмд]?м)(?!\p{L})", "iu"), &s, "$1 $2²");
    let s = put(re!(r"(\d) +г\.(?= +[а-яёіў])"), &s, "$1 г");
    sub(re!(QUANTITY, "iu"), &s, |m| quantity(m, network))
}

fn quantity(m: &Found, network: Option<&Gender>) -> String {
    let (a, sep, f, b, sep2, t) = (m.get(1), m.get(2), m.get(3), m.get(4), m.get(5), m.get(6));
    let key: String = m.get(7).to_lowercase().chars().filter(|c| !['.', ' '].contains(c)).collect();
    let u = if let Some(power) = key.chars().last().filter(|c| ['²', '³'].contains(c)) {
        unit(key.trim_end_matches(power)).unwrap_or("").to_string() + &power.to_string()
    } else {
        unit(if key.starts_with('°') { "°" } else { &key }).unwrap_or("").to_string()
    };
    let extra = match key.as_str() {
        "км/г" => " за гадзіну",
        "м/с" => " за секунду",
        "°c" | "°с" => " Цэльсія",
        "°f" => " Фарэнгейта",
        _ => "",
    };
    let pre = m.before();
    let after = m.after(64);
    let shared = is(re!(r"^ да [+\-]?\d+ "), after);
    let next = put(re!(r"^ да [+\-]?\d+ "), after, " ");
    let next = put(re!(r"^ [а-яёіў]+(?:ыя|ія|ых|іх|ымі|імі) ", "iu"), &next, " ");
    let next = find(re!(r"^ ([\p{L}\u0301ʼ'’]+)"), &next)
        .map_or(String::new(), |m| m.get(1).to_lowercase().replace('\u{301}', ""));
    let skip = [SMALL, GENITIVE, INSTRUMENTAL, DATIVE, NOT_NOUNS].iter().any(|list| list.contains(&next.as_str()));
    let w = if skip { "" } else { next.as_str() };
    let label =
        is(re!(r"[№§#] *$"), m.left(8)) || is(re!(r"^(артыкул|пункт|падпункт|нумар|раздзел)[аеу]?$"), &pre);
    let mut c = if label { NONE } else { case(&pre, if u.is_empty() { w } else { "" }, value(if b.is_empty() { a } else { b })) };
    if !label
        && u.is_empty()
        && count(value(a)) == 1
        && is(re!(r"(?:аў|оў|яў|ак|ят|ей|ат|ніц)$"), w)
        && is(re!(r"(?:^| )(?:убачы(?:ў|л[аі])|аддам|шукаем|запрасілі|бачылі) [^.!?;]*$", "iu"), m.left(72))
    {
        c = 'g';
    }
    let is_one = |v: &str| !v.is_empty() && count(value(v)) == 0;
    let is_two = |v: &str| !v.is_empty() && count(value(v)) == 1 && value(v) % 10.0 == 2.0;
    let one = is_one(a) || is_one(b);
    let gender = if !u.is_empty() {
        if is_feminine(&u) {
            'f'
        } else {
            'm'
        }
    } else if !label && f.is_empty() && t.is_empty() && (one || is_two(a) || is_two(b)) {
        agreement(w, c, !b.is_empty() || shared || !one, one, network)
    } else {
        NONE
    };
    let slash = sep == "/";
    let metres = |a: &str| value(a) as u64;
    let result = if !b.is_empty() {
        let both = range(&amount(a, f, "", c, gender, slash), &amount(b, t, "", c, gender, sep2 == "/"));
        match (u.is_empty(), t.is_empty()) {
            (true, _) => both,
            (_, true) => both + " " + &noun(&u, value(b), c),
            _ => both + " " + &noun(&u, 1.0, 'g'),
        }
    } else if u.is_empty()
        && !slash
        && is_half(f)
        && value(a) != 0.0
        && (HALF_WORDS.contains(&w) || PLURAL_MEASURES.contains(&w))
    {
        let feminine = !PLURAL_MEASURES.contains(&w) && w.ends_with(['ы', 'і']);
        match (value(a) == 1.0, feminine) {
            (true, true) => "паўтары".into(),
            (true, _) => "паўтара".into(),
            _ => number(a, if feminine { 'f' } else { 'm' }, c) + " з паловай",
        }
    } else if slash && ["дом", "д", "кватэра", "корпус"].contains(&pre.as_str()) {
        format!("{} дроб {}", number(a, NONE, NONE), number(f, NONE, NONE))
    } else if slash && value(a) + value(f) == 100.0 {
        format!("{} на {}", number(a, NONE, NONE), number(f, NONE, NONE))
    } else if value(a) <= 999_999.0 && !slash && key == "м" && f.is_empty() {
        distance(metres(a), c)
    } else if value(a) <= 999_999.0 && !slash && key == "км" && f.len() <= 3 {
        distance(metres(a) * 1000 + metres(&format!("{f:0<3}")), c)
    } else {
        amount(a, f, &u, c, gender, slash)
    };
    let letter = |s: &str| s.chars().next().is_some_and(char::is_alphabetic);
    let left = if letter(m.left(1)) { " " } else { "" };
    let right = if letter(m.after(1)) { " " } else { "" };
    format!("{left}{result}{extra}{right}")
}

pub fn phones(s: &str) -> String {
    let s = put(re!(r"(?<=\d)_(?=\d)"), s, " ");
    // A three-digit area code takes a six-digit local number, e.g. +375 152 74-12-34.
    sub(
        re!(r"(?<!\d)(?:(\+?375|8|\+\d{1,3})[ \-]?)?\(?(0?\d{2,3})\)?[ \-]?(\d{2,3})[ \-](\d\d)[ \-](\d\d)(?!\d)|\+375 *\(?(\d{2})\)? *(\d{3})(\d{2})(\d{2})(?!\d)|(?<!\d)\d{3}-\d\d-\d\d(?!\d)"),
        &s,
        |m| {
            let blocks: Vec<&str> = if m.opt(6).is_some() {
                vec!["+375", m.get(6), m.get(7), m.get(8), m.get(9)]
            } else if m.opt(2).is_some() {
                (1..6).map(|i| m.get(i)).collect()
            } else {
                m.all().split('-').collect()
            };
            let read = |v: &&str| {
                if let Some(code) = v.strip_prefix('+') {
                    return "плюс ".to_string() + &number(code, NONE, NONE);
                }
                if is(re!(r"^0[1-9]\d\d?$"), v) {
                    return "нуль ".to_string() + &number(v, NONE, NONE);
                }
                if v.starts_with('0') {
                    digits(v)
                } else {
                    number(v, NONE, NONE)
                }
            };
            blocks.iter().filter(|v| !v.is_empty()).map(read).collect::<Vec<_>>().join(" ")
        },
    )
}
