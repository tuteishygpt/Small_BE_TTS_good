//! Dates, years, centuries, references to laws, recipes and the time of day.
use super::{
    agreement::{case, case_after},
    numbers::{count, is_half, measure, noun, number, ordinal, value, NONE},
    quantities::{amount, range, unit_after},
    re::{is, put, re, sub, Found},
    tables::MONTHS,
};

const MONTH: &str = "студзеня|лютага|сакавіка|красавіка|мая|чэрвеня|ліпеня|жніўня|верасня|кастрычніка|лістапада|снежня\
                     |ма́я|траўня|травеня|верасьня|сьнежня";

fn capital(word: &str) -> String {
    let mut chars = word.chars();
    chars.next().map_or(String::new(), |c| c.to_uppercase().chain(chars).collect())
}

/// "24.06", "24.06.2024": a date, the time of day, or a decimal that is left alone.
fn dotted(m: &Found) -> String {
    let (d, month, y) = (m.get(1), m.get(2), m.get(3));
    let keep = m.all().to_string();
    let days = [0, 31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    let (day, number) = (value(d) as usize, value(month) as usize);
    let valid = day > 0 && days.get(number).is_some_and(|&last| day <= last);
    let written = || format!("{d} {}", MONTHS[number - 1]);
    if !y.is_empty() {
        let century = match y.len() {
            2 if value(y) < 50.0 => "20",
            2 => "19",
            _ => "",
        };
        return if valid { format!("{} {century}{y}", written()) } else { keep };
    }
    let (s, i) = (m.text, m.range().start);
    let pre = m.before();
    if month.len() < 2
        || m.left(1).contains(['+', '$', '€', '−'])
        || ["кошт", "цана", "курс", "даўжыня", "вага", "версія", "byn", "eur", "usd"].contains(&pre.as_str())
    {
        return keep;
    }
    // Check the unit before reading a decimal as a day.
    let after = m.after(32);
    if unit_after(&s[i..])
        || is(re!(r"^ (?:рубл|долар|гадзін|хвілін|секунд|працэнт|градус|кілаграм|(?:кіла)?метр)", "iu"), after)
    {
        return keep;
    }
    let context = m.left(40);
    let pair = re!(r"(?:[.:](?:00|1[3-9]|[2-5]\d) *(?:да|[–—-]) *$|^ *(?:да|[–—-]) *\d\d?[.:](?:00|1[3-9]|[2-5]\d))");
    let hours = is(
        re!(r"(?<![а-яёіў])(?:працуе|час|графік|гадзін)[^.!?;]{0,12}(?:\d\.\d\d(?: да | *[–—-] *))?$", "iu"),
        context,
    ) || is(pair, context)
        || is(pair, after);
    if day < 24
        && number < 60
        && (hours || ["у", "ў", "а"].contains(&pre.as_str()) || !valid && ["з", "да", "ад"].contains(&pre.as_str()))
    {
        return format!("{d}:{month}");
    }
    if valid {
        written()
    } else {
        keep
    }
}

fn date_end(pre: &str, join: &str, left: &str, right: &str) -> &'static str {
    if is(re!(r"^(сёнь?ня|заўтра|[уў]чора|панядзелак|аўторак|серада|чацвер|пятніца|субота|нядзеля|дата|на|па|за)$"), pre) {
        return "ае";
    }
    if !pre.is_empty() || join == " і " {
        return "ага";
    }
    if is(re!(r"^ *[—–-]"), right) {
        return "ае";
    }
    if is(re!(r"[:,;] *$"), left) {
        return "ага";
    }
    if is(re!(r"^ *(?:$|[.!?…/»”)])"), right) {
        "ае"
    } else {
        "ага"
    }
}

fn roman(text: &str) -> String {
    if text.starts_with(|c: char| c.is_ascii_digit()) {
        return text.into();
    }
    let values: Vec<i64> = text
        .chars()
        .map(|c| match c {
            'X' | 'Х' => 10,
            'V' => 5,
            _ => 1,
        })
        .collect();
    let sum: i64 = values
        .iter()
        .enumerate()
        .map(|(i, &v)| if v == 1 && values.get(i + 1).is_some_and(|&next| next > 1) { -1 } else { v })
        .sum();
    // A string of signs that is no number gives something negative at most by one.
    sum.max(0).to_string()
}

fn date(m: &Found) -> String {
    let (first, join, day, month, year, unit) = (m.get(1), m.get(2), m.get(3), m.get(4), m.get(5), m.get(6));
    let (pre, right) = (m.before(), m.after(16));
    let stop = unit == "г." && !pre.is_empty() && is(re!(r"^ [А-ЯЁІЎ]"), right);
    let end = if m.all().contains("-га") { "ага" } else { date_end(&pre, join, m.left(16), right) };
    let last = ordinal(
        day,
        match join {
            " па " => "ае",
            " да " => "ага",
            _ => end,
        },
    );
    let mut out = last.clone();
    if !first.is_empty() {
        let start = ordinal(first, end);
        out = if join.contains(['–', '—', '-']) { range(&start, &last) } else { start + join + &last };
    }
    out = out + " " + &put(re!("^мая$", "iu"), month, "ма́я");
    if !year.is_empty() {
        out = out + " " + &ordinal(year, "ага") + if unit == "году" { " году" } else { " года" };
    }
    if stop {
        out.push('.');
    }
    out
}

/// "у 2024 годзе", "1941–1945 гг."
fn year(m: &Found) -> String {
    let (a, b, mut unit) = (m.get(1), m.opt(2), m.get(3).to_string());
    let keep = m.all().to_string();
    let pre = m.before();
    let place = pre == "у" || pre == "ў";
    let genitive = pre == "перапіс" || case_after(&pre) == 'g';
    if (a.len() < 4 || b.is_none()) && ["гады", "гадоў"].contains(&unit.as_str()) {
        return keep;
    }
    if b.is_none() && a.len() < 4 {
        if unit == "год" || !place && !genitive && unit == "г." && !is(re!(r"^ *(?:да )?н\."), m.after(10)) {
            return keep;
        }
    }
    if let Some(b) = b {
        if place {
            return ordinal(a, "ым") + " — " + &ordinal(b, "ым") + " гадах";
        }
        let from = if pre == "з" { "" } else { "з " };
        return from.to_string() + &ordinal(a, "ага") + " па " + &ordinal(b, "ы") + " год";
    }
    if unit.ends_with('.') {
        unit = match (unit.as_str(), place, genitive) {
            ("гг.", true, _) => "гадах",
            ("гг.", _, true) => "гадоў",
            ("гг.", ..) => "гады",
            (_, true, _) => "годзе",
            (_, _, true) => "года",
            _ => "год",
        }
        .into();
    }
    let end = match unit.as_str() {
        "годзе" | "годам" => "ым",
        "года" | "году" => "ага",
        "гаду" => "аму",
        "гадах" | "гадоў" => "ых",
        "гады" => "ыя",
        _ => "ы",
    };
    ordinal(a, end) + " " + &unit
}

/// "XX ст.", "у 5 класе"
fn century(m: &Found) -> String {
    // Unlike upstream, "І" that begins a sentence is a conjunction: "І курс, які гэты клан рэалізуе."
    let first = is(re!(r#"(?:^|[.!?…—–\-])[\s«"“”»(]*$"#), m.left(4));
    if m.get(1) == "І" && m.opt(2).is_none() && first && is(re!("^(?:клас|курс|паверс)"), m.get(4)) {
        return m.all().into();
    }
    let (x, y, label, mut word) = (m.get(1), m.opt(2), m.get(3), m.get(4).to_string());
    let pre = m.before();
    if word.ends_with('.') {
        let place = pre == "у" || pre == "ў";
        let genitive = case_after(&pre) == 'g'
            || is(re!(r"^(канцы|пачатку|сярэдзіне|гады|гадах|палове|касцёл|храм|царква|помнік|будынак|замак|палац)$"), &pre);
        word = "стагоддз".to_string()
            + match (y.is_some(), place, genitive) {
                (true, true, _) => "ях",
                (true, _, true) => "яў",
                (false, false, true) => "я",
                (true, ..) | (false, true, _) => "і",
                _ => "е",
            };
    }
    let end = if is(re!("[ая]ў?$"), &word) {
        "ага"
    } else if word == "стагоддзе" {
        "ае"
    } else if is(re!("([еі]|ам|ях)$"), &word) {
        "ым"
    } else if word.ends_with('у') {
        "аму"
    } else {
        "ы"
    };
    let second = y.map_or(String::new(), |y| " — ".to_string() + &ordinal(&roman(y), end));
    format!("{}{second}{label} {word}", ordinal(&roman(x), end))
}

/// "Мікалай II", "том IV"
fn regnal(m: &Found) -> String {
    let (word, x) = (m.get(1), m.get(2));
    let n = roman(x);
    if is(re!(r"^(том|раздзел|частка|кніга|глава|акт|тэрмін|томік)$", "iu"), word) {
        return format!("{word} {}", ordinal(&n, if word.ends_with('а') { "ая" } else { "ы" }));
    }
    if ["І", "Х"].contains(&x) || !is(re!(r"^[А-ЯЁІЎ][а-яёіў]+$"), word) {
        return m.all().into();
    }
    format!("{word} {}", capital(&ordinal(&n, if word.ends_with(['а', 'я']) { "ая" } else { "ы" })))
}

pub fn calendar(s: &str) -> String {
    let s = sub(re!(r"(?<![\d.])(\d\d?)\.(\d\d?)(?:\.(\d{4}|\d\d))?(?!\d|\.\d)"), s, dotted);
    let s = sub(
        re!(format!(r"(\d\d? (?:{MONTH})) *[–—-] *(?=\d\d? (?:{MONTH}))"), "iu"),
        &s,
        |m| {
            let from = if ["з", "зь", "ад"].contains(&m.before().as_str()) { "" } else { "з " };
            format!("{from}{} да ", m.get(1))
        },
    );
    let s = sub(
        re!(
            format!(
                r"(?<![\d:])(?:([0-3]?\d)( *[–—-] *| і | па | да ))?([0-3]?\d)(?:-га)? +({MONTH})(?: +(\d{{4}})(?: +(года|году|г\.))?)?(?![\p{{L}}\d])"
            ),
            "iu"
        ),
        &s,
        date,
    );
    let s = super::stops(&s);
    let s = sub(re!(r"(?<=\()(\d{4}) *[–—-] *(\d{4})(?=\))"), &s, |m| {
        format!("з {} па {}", ordinal(m.get(1), "ага"), ordinal(m.get(2), "ы"))
    });
    let s = sub(re!(r"(?<!\d)(\d{4})\((\d)\) *[–—-] *(\d{4})"), &s, |m| {
        let (a, k, b) = (m.get(1), m.get(2), m.get(3));
        if is(re!(r"^ +г(?:а|г?\.)"), &m.text[m.range().end..]) {
            return format!("{a}–{b}");
        }
        format!("з {} ці {} па {} год", ordinal(a, "ага"), ordinal(k, "ага"), ordinal(b, "ы"))
    });
    let s = put(
        re!(r"(?<!\p{L})([УуЎў] (?:1\d|20)\d\d) (?=[а-яёіў]+(?:лі|ла|ўся|лася|ліся|ецца|ыў)(?!\p{L})|[–—] [а-яёіў])"),
        &s,
        "$1 годзе ",
    );
    let s = sub(re!(r"(?<!\d)(\d{2,4})-(я|х) +гг\."), &s, |m| {
        if m.get(2) == "я" {
            return ordinal(m.get(1), "ыя") + " гады";
        }
        ordinal(m.get(1), "ых") + if ["у", "ў"].contains(&m.before().as_str()) { " гадах" } else { " гадоў" }
    });
    let s = sub(re!(r"(?<!\d)(\d{4})(?= +(?:па|да) +\d{4} +г)"), &s, |m| ordinal(m.get(1), "ага"));
    let s = sub(re!(r"(?<!\d)(\d{2})(\d\d) *[–—-] *(\d\d)(?= +(?:гг\.|гадах|гады|гадоў))"), &s, |m| {
        let next = value(m.get(1)) as u64 + u64::from(value(m.get(3)) < value(m.get(2)));
        format!("{}{}–{next}{}", m.get(1), m.get(2), m.get(3))
    });
    let s = sub(
        re!(r"(?<!\d)(\d{3,4})(?: *[–—-] *(\d{3,4}))? *(гг?\.|гадоў|гадах|гады|годзе|года|году|годам|год|гаду)(?![\p{L}\d])", "iu"),
        &s,
        year,
    );
    let s = sub(
        re!(r"(?<![\p{L}\p{M}\d])([XІIVХ]{1,7}|\d\d?)(?: *[–—-] *([XІIVХ]{1,7}|\d\d?))?( «[А-ЯЁІЎ]»)? +(ст(?:ст)?\.(?! *м\.)|стагоддз[еяіу]|клас(?:е|а|у|ам)?|курс(?:е|а|у)?|паверсе)(?!\p{L})"),
        &s,
        century,
    );
    let s = sub(re!(r"(?<![\p{L}\p{M}])([А-ЯЁІЎа-яёіў]+) +([XІIVХ]{1,7})(?!\p{L})"), &s, regnal);
    sub(re!(r"(?<!\d)(\d+)-(ага|га|аму|му|м|ы|і|я|ая|ае|е|ую|ю|ыя|ія|ых|іх|х|й)(?!\p{L})"), &s, |m| {
        let end = match m.get(2) {
            "я" if is(re!(r"^(?: +гад| +стагодд)"), &m.text[m.range().end..]) => "ыя",
            "га" => "ага",
            "му" => "аму",
            "м" => "ым",
            "і" => "ы",
            "я" => "ая",
            "е" => "ае",
            "ю" => "ую",
            "ія" => "ыя",
            "іх" | "х" => "ых",
            "й" => "ай",
            other => other,
        };
        ordinal(m.get(1), end)
    })
}

/// "п. 2 арт. 3", "2 ст. л. мукі": before "ст." can become a century or "л" a litre.
pub fn references(s: &str) -> String {
    let s = sub(re!(r"(?<!\p{L})(?:пп?|ч|арт)\. *\d+(?: (?:пп?|ч|арт)\. *\d+)*", "iu"), s, |m| {
        let pre = m.before();
        let mut form = if case_after(&pre) == 'g' {
            1
        } else if pre == "у" || pre == "ў" {
            2
        } else {
            0
        };
        sub(re!(r"([а-я]+)\. *(\d+)", "iu"), m.all(), |m| {
            let names = match m.get(1).to_lowercase().as_str() {
                "п" => ["пункт", "пункта", "пункце"],
                "пп" => ["падпункт", "падпункта", "падпункце"],
                "ч" => ["частка", "часткі", "частцы"],
                _ => ["артыкул", "артыкула", "артыкуле"],
            };
            let name = names[form];
            form = 1;
            format!("{name} {}", number(m.get(2), NONE, NONE))
        })
    });
    sub(
        re!(r"(?<![\d.,/])(\d+)(?:([/.,])(\d+))? *(ч|ст)\. *(л\.|лыж(?:к[аіу]|ак)(?!\p{L}))", "iu"),
        &s,
        |m| {
            let (n, sep, f, word) = (m.get(1), m.get(2), m.get(3), m.get(5));
            let pre = m.before();
            let stem = if m.get(4).to_lowercase() == "ч" { "чайн" } else { "сталов" };
            let genitive = case_after(&pre) == 'g';
            let accusative = word.ends_with('у')
                || ["на", "па", "за"].contains(&pre.as_str())
                || is(re!(r"(?:^| )(?:дадайце|вазьміце|уліце|усыпце|пакладзіце) (?:[^!?;]* і )?$", "iu"), m.left(72));
            let case = if genitive {
                'g'
            } else if accusative {
                'a'
            } else {
                NONE
            };
            if !f.is_empty() {
                let value = if sep != "/" && value(n) == 1.0 && is_half(f) {
                    "паўтары".into()
                } else {
                    amount(n, f, "", case, 'f', sep == "/")
                };
                return format!("{value} {stem}ай лыжкі");
            }
            let k = count(value(n));
            let end = match (k != 0, genitive, accusative) {
                (true, true, _) => "ых лыжак",
                (true, ..) if k == 2 => "ых лыжак",
                (true, ..) => "ыя лыжкі",
                (_, true, _) => "ай лыжкі",
                (_, _, true) => "ую лыжку",
                _ => "ая лыжка",
            };
            format!("{} {stem}{end}", number(n, 'f', case))
        },
    )
}

/// The time of day, or a score.
pub fn time(s: &str) -> String {
    let s = sub(
        re!(r"(?<![\p{L}\p{M}\d])([УуЎў] )?(\d\d?)[:.]([0-5]\d) *[–—-] *(\d\d?)[:.]([0-5]\d)(?!\d)"),
        s,
        |m| {
            let (pre, h, min, k, t) = (m.get(1), m.get(2), m.get(3), m.get(4), m.get(5));
            let word = m.before();
            if value(h) > 23.0
                || value(k) > 23.0
                || !m.all().contains(':') && !["працуем", "працуе", "графік", "час"].contains(&word.as_str())
            {
                return m.all().into();
            }
            let at = |h: &str, min: &str| {
                let minutes = if value(min) != 0.0 { " ".to_string() + &measure(min, "хвілін", 'g') } else { String::new() };
                measure(h, "гадзін", 'g') + &minutes
            };
            let from = match pre {
                _ if word == "з" || word == "ад" => "",
                "У " => "З ",
                _ => "з ",
            };
            let start = if value(min) == 0.0 && value(t) == 0.0 { number(h, 'f', 'g') } else { at(h, min) };
            format!("{from}{start} да {}", at(k, t))
        },
    );
    let s = put(re!(r"(?<!\p{L})([аА]) ([01]?\d|2[0-4]) гадз\."), &s, "$1 $2 гадзіне");
    // "а" can also mean "but": require a word about time.
    let s = sub(re!(r"(?<!\p{L})([аА]) ([01]?\d|2[0-4])(?!\d|[:.,]\d|[-–])"), &s, |m| {
        let left = m.left(48).to_lowercase();
        let phrase = left.rsplit([',', '.', '!', '?', ';', ':']).next().unwrap_or("");
        let cue = re!(r"^(пачатак|канец|сустрэ|сустра|прыйш|вярну|прыбы|збяр|збор|прыход|прыед|пачн|канцэрт|выйдз|будз|старт|чака|адбудз)");
        let hour = is(re!(r"^ гадзіне(?!\p{L})"), &m.text[m.range().end..])
            || phrase.trim().split(' ').rev().take(4).any(|w| is(cue, w));
        if hour {
            format!("{} {}", m.get(1), ordinal(m.get(2), "ай"))
        } else {
            m.all().into()
        }
    });
    sub(re!(r"(?<!\d)(\d{1,2}):(\d{1,2})(?::(\d\d))?(?!\d)"), &s, |m| {
        let (h, min, sec) = (m.get(1), m.get(2), m.get(3));
        let pre = m.before();
        let left = m.left(72);
        let context = left.rsplit(['.', '!', '?', ';']).next().unwrap_or("").to_lowercase();
        if pre == "за"
            && sec.is_empty()
            && min.len() == 2
            && value(min) < 60.0
            && is(re!(r"(?:прабег|праплы|праех|пераадол|дыстанцы|\d *к?м )"), &context)
        {
            return format!("{} {}", measure(h, "хвілін", 'a'), measure(min, "секунд", 'a'));
        }
        let score = re!(r"(?:^| )(?:лік(?:ам)?(?!\p{L})|рахун[ак]|вынік(?!\p{L})|перамаг|прайгра|згулял|нічы[яю])");
        if min.len() < 2
            || value(min) >= 60.0
            || value(h) > 23.0
            || !["у", "ў", "а", "з", "да", "ад"].contains(&pre.as_str()) && is(score, &context)
        {
            return format!("{} : {}", number(h, NONE, NONE), number(min, NONE, NONE));
        }
        if pre == "а" {
            let minutes = if value(min) != 0.0 { " ".to_string() + &number(min, NONE, NONE) } else { String::new() };
            return ordinal(h, "ай") + &minutes;
        }
        let case = case(&pre, "", f64::NAN);
        let clock = |n: &str, unit: &str| format!("{} {}", number(n, 'f', case), noun(unit, value(n), case));
        let mut out = clock(h, "гадзін");
        if value(min) != 0.0 || !sec.is_empty() {
            out = out + " " + &clock(min, "хвілін");
        } else if pre.is_empty() {
            out += " роўна";
        }
        if !sec.is_empty() {
            out = out + " " + &clock(sec, "секунд");
        }
        out
    })
}
