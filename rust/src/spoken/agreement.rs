//! The case and gender that a number takes from the words around it.
use super::{
    gender::Gender,
    numbers::{count, is_feminine, NONE},
    re::{is, re},
    tables::*,
};

/// The case after the word `pre` and before the noun `word`; `n` is the number (NaN when it does not matter).
pub fn case(pre: &str, word: &str, n: f64) -> char {
    if is(re!(r"^(да|ад|каля|без|для|пасля|пасьля|звыш|больш|менш|дасягнуў|сярод|працягу|цягам|межах|[уў] памеры|на вышыні|на адлеглась?ці|паводле|замест|кругом)$"), pre) {
        return 'g';
    }
    if ["з", "са", "зь"].contains(&pre) {
        return if is(re!(r"(?:мі|ам|ем|ой|ай|ю)$"), word) { 'i' } else { 'g' };
    }
    if ["між", "паміж", "перад", "над", "пад"].contains(&pre) {
        return 'i';
    }
    if ["к", "даводзіцца", "дзякуючы", "насустрач"].contains(&pre)
        || (count(n) != 0 && word != "разам" && is(re!(r"[ая]м$"), word))
    {
        return 'd';
    }
    if pre == "пры" {
        return 'l';
    }
    let place = ["у", "ў", "на", "аб", "па"].contains(&pre);
    if place && count(n) == 0 && is(re!(r"(?:дзе|не|цы|зе|ку|ме|ле|це|ры|се)$"), word) {
        return 'l';
    }
    if place && is(re!(r"[ая]х$"), word) {
        return 'l';
    }
    if ["праз", "у", "ў", "на", "за", "па"].contains(&pre) || word.ends_with(['у', 'ю']) {
        return 'a';
    }
    NONE
}

/// The case after a word alone.
pub fn case_after(pre: &str) -> char {
    case(pre, "", f64::NAN)
}

fn singular(word: &str) -> Option<&'static str> {
    SINGULAR.iter().find(|x| x.0 == word).map(|x| x.1)
}

fn is_neuter(word: &str) -> bool {
    SINGULAR.iter().any(|x| x.0 == word || x.1 == word)
}

/// The gender of the counted noun `word`. `one`: the number ends in 1.
pub fn agreement(word: &str, case: char, plural: bool, one: bool, network: Option<&Gender>) -> char {
    if !is(re!(r"^[а-яёіўʼ'’]{2,}$"), word) {
        return 'm';
    }
    if is(re!(r"^(гадзін|хвілін|тысяч)аў$"), word) {
        return 'f';
    }
    if let Some((_, unit)) = UNITS.iter().find(|x| x.0 == word) {
        return if is_feminine(unit) { 'f' } else { 'm' };
    }
    if plural && is(re!(r"^(крэсл|вокн|слов|канцэрт)амі$"), word) {
        return 'm';
    }
    if !plural {
        if is(re!(r"^сь?вяты$"), word) {
            return 'm';
        }
        let ends = |list: &[&str]| list.iter().any(|e| word.ends_with(e));
        match case {
            'a' if ends(&["у", "ю"]) => return 'f',
            'i' if ends(&["ой", "ай", "яй", "ю"]) => return 'f',
            'g' if ends(&["ы", "і"]) => return 'f',
            'i' if ends(&["ам", "ем"]) => return 'm',
            'g' if ends(&["а", "я", "у"]) => return 'm',
            _ => {}
        }
        if case == NONE || case == 'a' {
            if ends(&["о", "е", "ё"]) || is_neuter(word) {
                return 'n';
            }
            if ["мужчына", "тата", "бацька", "дзядуля", "старшыня", "суддзя"].contains(&word) {
                return 'm';
            }
            if ["ноч", "рэч"].contains(&word) {
                return 'f';
            }
            if is(re!(r"[бвгджзкмнпрстфхцчш]$"), word) {
                return 'm';
            }
        }
    }
    let infer = |word: &str, plural| network.and_then(|n| n.guess(word, plural));
    let gender = infer(word, plural).unwrap_or_else(|| guess(word, plural));
    if !plural || !one || gender == 'f' {
        return gender;
    }
    let form = singular(word).map(String::from).or_else(|| {
        is(re!(r"[ае]нні$"), word).then(|| word.trim_end_matches('і').to_string() + "е")
    });
    form.map_or(gender, |form| infer(&form, false).unwrap_or('n'))
}

fn guess(word: &str, plural: bool) -> char {
    if is_neuter(word) || is(re!(r"[ае]нні$"), word) {
        return 'n';
    }
    if plural && is(re!(r"(?:ак|ніц)$"), word) && word != "сабак" {
        return 'f';
    }
    if is(re!(r"^(сябро[ўв]к|вучаніц|настаўніц|велічын)"), word) {
        return 'f';
    }
    if MASCULINE_PLURALS.contains(&word)
        || is(re!(r"^(дом|мужчын|тата|месяц|градус|дзец|дзець|дзён|аўтобус|бацьк|дзядул|старшын|суддз|дн|рубл|госц|вучн|кон|дам|сябр|чалавек|тыдн|пако|хлоп|раз|гарад|яблык|кат[ыа]|сабак|алоўк|брат|вучэбнік|тэлефон|камп’ютар)"), word)
    {
        return 'm';
    }
    if is(re!(r"^(гадзін|хвілін|секунд|кнізе|вуліцы)"), word) {
        return 'f';
    }
    if is(re!(r"^(дзіця|імя|жыццё|мора|сонца|поле|пытанне|прадпрыемства|паведамленне|заданне)$|[оеё]$"), word) {
        return 'n';
    }
    if is(re!(r"^(ноч|рэч|любо[ўв]|дзвер|кніг|рук|жанчын|дзяўч|машын|краін|сям[ʼ'’]|тысяч|старон|школ|кватэр|вуліц|раніцы)"), word) {
        return 'f';
    }
    if word.ends_with(['а', 'я', 'у', 'ю']) || plural && word.ends_with(['ы', 'і']) {
        'f'
    } else {
        'm'
    }
}
