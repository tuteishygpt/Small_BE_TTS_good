//! Numerals, ordinals and units in the case and gender they need.
use super::{
    re::{is, put, re},
    tables::*,
};

/// Case: 'g', 'i', 'd', 'l', 'a', or `NONE` for the nominative. Gender: 'm', 'f', 'n' or `NONE`.
pub const NONE: char = ' ';

/// A number as JavaScript reads it: exact below 2^53, "" is 0.
pub fn value(digits: &str) -> f64 {
    if digits.is_empty() {
        0.0
    } else {
        digits.parse().unwrap_or(f64::NAN)
    }
}

/// Which form follows the number: 0 as after one, 1 as after two to four, 2 the rest.
pub fn count(n: f64) -> usize {
    if n % 100.0 >= 11.0 && n % 100.0 <= 14.0 {
        2
    } else if n % 10.0 == 1.0 {
        0
    } else if n % 10.0 >= 2.0 && n % 10.0 <= 4.0 {
        1
    } else {
        2
    }
}

/// The place of 0-19, a round ten or a round hundred in the lists.
fn index(n: u64) -> usize {
    (match n {
        0..20 => n,
        20..100 => 18 + n / 10,
        _ => 27 + n / 100,
    }) as usize
}

fn forms(case: char) -> &'static [&'static str] {
    match case {
        'i' => INSTRUMENTAL,
        'd' => DATIVE,
        _ => GENITIVE,
    }
}

fn part(n: u64, gender: char, case: char) -> String {
    let word = SMALL[index(n)];
    if case == NONE || case == 'a' {
        return match (n, gender) {
            (1, 'f') if case == 'a' => "адну",
            (1, 'f') => "адна",
            (1, 'n') => "адно",
            (2, 'f') => "дзве",
            _ => word,
        }
        .into();
    }
    let f = forms(case);
    let stem = || word.chars().take(word.chars().count() - 2).collect::<String>();
    match n {
        1 | 2 if gender == 'f' => f[9 + n as usize].into(),
        0 if case == 'l' => "нулі".into(),
        1 if case == 'l' => "адным".into(),
        0..10 => f[n as usize].into(),
        10..40 => stem() + if case == 'i' { "ццю" } else { "ці" },
        40 => "сарака".into(),
        41..90 => f[n as usize / 10].to_string() + if case == 'i' { "дзесяццю" } else { "дзесяці" },
        90 => word.into(),
        91..200 => "ста".into(),
        _ => {
            f[n as usize / 100].to_string()
                + match case {
                    'g' => "сот",
                    'i' => "стамі",
                    'd' => "стам",
                    _ => "стах",
                }
        }
    }
}

pub const SCALES: [&str; 4] = ["", "тысяч", "мільён", "мільярд"];

pub fn is_feminine(root: &str) -> bool {
    ["тысяч", "гадзін", "хвілін", "секунд", "капеек"].contains(&root)
}

/// The unit `root` (a value of `UNITS`) after the number `n`.
pub fn noun(root: &str, n: f64, case: char) -> String {
    let k = count(n);
    let many = k != 0;
    if root.ends_with(['²', '³']) {
        let end = match (many, case) {
            (true, 'i') => "ымі",
            (true, 'd') => "ым",
            (true, 'l' | 'g') => "ых",
            (true, _) => ["", "ыя", "ых"][k],
            (false, 'i' | 'l') => "ым",
            (false, 'd') => "аму",
            (false, 'g') => "ага",
            (false, _) => "ы",
        };
        let adjective = if root.ends_with('²') { "квадратн" } else { "кубічн" };
        return format!("{adjective}{end} {}", noun(root.trim_end_matches(['²', '³']), n, case));
    }
    if root == "еўра" {
        return root.into();
    }
    if root == "руб" {
        return match (many, case) {
            (true, 'i') => "рублямі",
            (true, 'd') => "рублям",
            (true, 'l') => "рублях",
            (true, _) if case == 'g' || k == 2 => "рублёў",
            (true, _) => "рублі",
            (false, 'g') => "рубля",
            (false, 'i') => "рублём",
            (false, 'd') => "рублю",
            (false, 'l') => "рублі",
            (false, _) => "рубель",
        }
        .into();
    }
    let feminine = is_feminine(root);
    let penny = root == "капеек";
    let stem = if penny { "капейк" } else { root };
    if many {
        return match case {
            'i' => format!("{stem}амі"),
            'd' => format!("{stem}ам"),
            'l' => format!("{stem}ах"),
            _ if case == 'g' || k == 2 => format!("{root}{}", if feminine { "" } else { "аў" }),
            _ => format!("{stem}{}", if penny { "і" } else { "ы" }),
        };
    }
    let softened = |s: &str| put(re!("д$"), s, "дз") + "е";
    if feminine {
        return match case {
            'l' | 'd' if penny => "капейцы".into(),
            'l' | 'd' if root == "тысяч" => "тысячы".into(),
            'l' | 'd' => softened(stem),
            'g' if penny => format!("{stem}і"),
            'g' => format!("{stem}ы"),
            'i' => format!("{stem}ай"),
            'a' => format!("{stem}у"),
            _ => format!("{stem}а"),
        };
    }
    match case {
        'l' if root.ends_with('р') => format!("{root}ы"),
        'l' => softened(&put(re!("т$"), root, "ц")),
        'g' => format!("{root}а"),
        'i' => format!("{root}ам"),
        'd' => format!("{root}у"),
        _ => root.into(),
    }
}

/// Digit by digit.
pub fn digits(text: &str) -> String {
    sub_digits(text).trim().into()
}

fn sub_digits(text: &str) -> String {
    text.chars().map(|c| c.to_digit(10).map_or(c.into(), |d| SMALL[d as usize].to_string() + " ")).collect()
}

/// Whole numbers below 10^12; longer ones are read digit by digit.
pub fn number(n: &str, gender: char, case: char) -> String {
    let v = value(n);
    if v < 1e12 {
        integer(v as u64, gender, case)
    } else {
        digits(n)
    }
}

pub fn integer(n: u64, gender: char, case: char) -> String {
    if n == 0 {
        return part(0, gender, case);
    }
    let mut out = Vec::new();
    for j in (0..4).rev() {
        let v = n / 1000u64.pow(j) % 1000;
        if v == 0 {
            continue;
        }
        let r = v % 100;
        if v >= 100 {
            out.push(part(v - r, NONE, case));
        }
        if r >= 20 {
            out.push(part(r - r % 10, NONE, case));
        }
        let last = if r < 20 { r } else { r % 10 };
        if last != 0 {
            let gender = match j {
                0 => gender,
                1 => 'f',
                _ => 'm',
            };
            out.push(part(last, gender, case));
        }
        if j != 0 {
            out.push(noun(SCALES[j as usize], v as f64, case));
        }
    }
    out.join(" ")
}

/// An ordinal with the ending of "першы": ы, ая, ае, ага, ым...
pub fn ordinal(n: &str, end: &str) -> String {
    if value(n) < 1e12 {
        ordinal_of(value(n) as u64, end)
    } else {
        number(n, NONE, NONE)
    }
}

pub fn ordinal_of(n: u64, end: &str) -> String {
    let r = n % 100;
    let last = if r == 0 {
        n % 1000
    } else if r < 20 || r % 10 == 0 {
        r
    } else {
        r % 10
    };
    let mut prefix = n - last;
    let mut stem = if last >= 200 {
        GENITIVE[last as usize / 100].to_string() + "сот"
    } else {
        ORDINALS[index(last)].to_string()
    };
    if last == 0 && n != 0 {
        let j = if n % 1_000_000 != 0 {
            1
        } else if n % 1_000_000_000 != 0 {
            2
        } else {
            3
        };
        let k = n / 1000u64.pow(j);
        // "двухсотпяцідзясяцітысячны": the parts run together
        stem = if k == 1 { String::new() } else { integer(k, NONE, 'g').replace(' ', "") };
        stem = stem + SCALES[j as usize] + "н";
        prefix = 0;
    }
    let mut end = end.to_string();
    if last == 3 {
        end = match end.as_str() {
            "ы" => "і",
            "ая" => "яя",
            "ую" => "юю",
            "ае" => "яе",
            "ага" => "яга",
            "ым" => "ім",
            "аму" => "яму",
            "ыя" => "ія",
            "ых" => "іх",
            "ай" => "яй",
            "ымі" => "імі",
            other => other,
        }
        .into();
    }
    if last == 2 {
        end = put(re!("^ы"), &end, "і");
    }
    if n == 0 || last == 2 || last == 40 {
        end = put(re!("^а(?=[егйм])"), &end, "о");
    }
    let prefix = match prefix {
        0 => String::new(),
        p => put(re!("^адна "), &integer(p, NONE, NONE), "") + " ",
    };
    prefix + &stem + &end
}

/// "30-гадовы": the inflected parts of a compound run together, with special stems for 1, 100 and 1000.
pub fn compound(n: &str, word: &str) -> String {
    if value(n) == 100.0 && word.ends_with("дз") {
        return format!("ста{word}");
    }
    let stem = put(re!("адной тысячы|тысячы?"), &number(n, NONE, 'g'), "тысяча").replace("аднаго", "адна");
    put(re!(r"(?<![\p{L}\p{M}])ста(?= |$)"), &stem, "сто").replace(' ', "") + word
}

/// A number with its unit.
pub fn measure(n: &str, unit: &str, case: char) -> String {
    let gender = if is_feminine(unit) { 'f' } else { 'm' };
    format!("{} {}", number(n, gender, case), noun(unit, value(n), case))
}

pub fn is_half(fraction: &str) -> bool {
    is(re!("^50*$"), fraction)
}
