use be_phonemizer::{dictionary::Dictionary, engine::Engine, frontend::Frontend, tokens};
use std::{
    error::Error,
    fs::File,
    io::{self, BufRead, BufWriter, Write},
};

const USAGE: &str =
    "usage: be-phonemizer [ipa|stress|symbols|check|strict]   one text per input line
       be-phonemizer pack DICTIONARY.tsv DICTIONARY.fst
  ipa      text -> IPA (default)
  stress   text -> text with stress marks
  symbols  text -> TTS symbols
  check    what has to be written out in words: reason and piece, or an empty line
  strict   stressed text -> IPA exactly as Java BelG2P gives it; ERR for a line it rejects";

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mode = args.first().map_or("ipa", String::as_str);
    if mode == "pack" && args.len() == 3 {
        let mut out = BufWriter::new(File::create(&args[2])?);
        Dictionary::from_path(&args[1])?.write_compact(&mut out)?;
        return Ok(out.flush()?);
    }
    if args.len() > 1 || !["ipa", "stress", "symbols", "check", "strict"].contains(&mode) {
        return Err(USAGE.into());
    }
    let frontend = Frontend::new()?;
    let strict = Engine::strict_upstream(Dictionary::from_compact(
        &include_bytes!("../data/dictionary.fst")[..],
    )?)?;
    let mut out = BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let line = line?;
        let result = match mode {
            "stress" => frontend.stressed(&line),
            "check" => frontend
                .needs_normalization(&line)
                .map_or(String::new(), |(reason, piece)| {
                    format!("{}\t{piece}", reason.name())
                }),
            "strict" => strict.text(&line).unwrap_or_else(|_| "ERR".into()),
            "symbols" => {
                let ids = frontend.phonemize(&line, false)?.tokens.ids;
                ids.iter()
                    .map(|&i| tokens::symbols()[i])
                    .collect::<Vec<_>>()
                    .join(" ")
            }
            _ => frontend.ipa(&line)?,
        };
        writeln!(out, "{result}")?;
    }
    Ok(out.flush()?)
}
