# be-phonemizer

Беларускі тэкст → націскі → IPA → 106 сімвалаў `BE_SYMBOLS`. Увесь ланцужок на Rust, без Java, без сеткі і без кэшу. Слоўнікі і мадэль націскаў убудаваныя ў бібліятэку.

## Усталяванне

```bash
pip install ./rust                      # патрэбны Rust (https://rustup.rs)
pip install wheels/be_phonemizer-0.4.0-cp310-abi3-win_amd64.whl   # гатовы пакет для Windows, Python 3.10+
```

Пакета няма на PyPI, таму `pip install be-phonemizer` не падыдзе.

## Выкарыстанне

```python
import be_phonemizer
f = be_phonemizer.Frontend(["О'Бра́ен"])        # свае словы з націскам, можна без іх
f.stress("Прывітанне, свет")                    # "Прывіта́нне, све́т"
f.ipa("Прывітанне, свет")                       # IPA у запісе BelG2P
f.needs_normalization("Пяць руб.")               # ("abbreviation", "руб."); None, калі тэкст можна чытаць
p = f.phonemize("Гэта *вельмі* добра", focus=True)
p.ids, p.stress, p.focus, p.marks, p.unknown
f.ipa("У 2024 годзе")                           # лічбы чытаюцца словамі: як f.ipa("У дзве тысячы дваццаць чацвёртым годзе")
f.ipa("У 2024 годзе", normalize=False)          # тэкст як напісаны, без нармалізацыі
```

З каманднага радка (адзін тэкст на радок): `cargo run --release -- ipa < тэксты.txt`. Рэжымы: `ipa`, `stress`, `symbols`, `normalize`, `check`, `strict`. З `--raw` першыя тры не нармалізуюць тэкст.

## Адкуль бярэцца націск

Па чарзе, першы адказ перамагае:

1. знак націску `U+0301` у самім тэксце;
2. спіс карыстальніка (`src/liltts/be_stress.txt` у праекце);
3. слоўнік `StressStat` з BelVoice;
4. слоўнік слоў без амографаў `StressNoHomographs` з BelVoice;
5. нейрасетка `StressML` з BelVoice (прыкладна 11 мс на новае слова, потым адказ запамінаецца).

Слоўнік `StressUsual` не ўключаны, бо ён ставіць націск і на службовыя словы, напрыклад «што».
Амографы (`му́ка` / `мука́`) па сэнсе не адрозніваюцца: калі націск важны, пастаўце яго ў тэксце.

## Нармалізацыя

`stress`, `ipa` і `phonemize` самі пішуць словамі тое, што пры чытанні гучыць іначай, чым напісана. Паглядзець гэты тэкст можна праз `Frontend.normalize(text)`, выключыць нармалізацыю — праз `normalize=False` (у Rust гэта метады `*_as_written`).


- лічбы ў патрэбным склоне і родзе: «каля 15 чалавек» → «каля пятнаццаці чалавек», «2 кнігі» → «дзве кнігі»;
- даты, гады, стагоддзі, час: «у 2024 годзе», «24.06.2024», «XX ст.», «а 18:30»;
- адзінкі, грошы, дробы, дыяпазоны: «10 м/с», «1 250,50 руб.», «1/4 шклянкі», «10–12 хв»;
- скароты, ініцыялы, абрэвіятуры: «вул.», «і г.д.», «ЗША» → «зэшаа́»;
- лацінку, тэлефоны, адрасы сайтаў: «Wi-Fi» → «вай-фай».

Пазнакі `*слова*` і `[speed=0.8]…[/speed]` застаюцца каля тых самых слоў. Рэжым каманднага радка: `normalize`.

Гэта перанос `web/language/normalize.mjs` з [molind/uholas-tts](https://github.com/molind/uholas-tts) (рэвізія `985cfc5`), код у `src/spoken/`. Функцыя `spoken::read` дае тое самае, што арыгінал, апроч дзвюх правак: скарот пасля злучка не разгортваецца («чорна-бел.»), а ўкраінскія «ї» і «є» чытаюцца як «і» і «е». Род назоўніка падказвае маленькая сетка `data/gender.bin`.

Гэта правілы, а не разуменне тэксту, таму памылкі магчымыя. Для расшыфровак запісаў нармалізацыя не падыходзіць: дыктар мог прачытаць лічбу іначай. Там патрэбныя `needs_normalization` і `normalize=False`.

## Што не чытаецца без нармалізацыі

`needs_normalization` — перанос `NormalizationLLM.needs_text_normalization` з BelVoice. Ён вяртае першую прычыну і фрагмент тэксту:

- `character`: лічба, лацінка або знак (`%`, `№`);
- `russian_letter`: и, щ, ъ;
- `acronym`: «ЗША»;
- `abbreviation`: «руб.», «г.зн.», «гл. далей»;
- `mixed_case`: «БелТА»;
- `no_vowels`: «млн», «кг».

Калі сказ пачынаецца з малой літары пасля кароткага слова («ён бачыў твар. сорак гадоў»), праверка памылкова прымае яго за скарот. Ініцыялы («Я. Колас») яна не заўважае. Так і ў BelVoice.

## Чым адрозніваецца ад belg2p-rs і BelG2P

- Слова з вялікай літары шукаецца ў слоўніку і ў ніжнім рэгістры («Адзін» чытаецца як «адзін»).
- Апостраф можа быць `'`, `’` або `ʼ`.
- Вядомыя межы слоў у IPA, таму `*слова*` і `[speed=…]` трапляюць на патрэбныя гукі.
- Рэжым `strict` адключае гэтыя змены і павінен даваць тое самае, што Java BelG2P. Узор яе адказаў ляжыць у `tests/data`.

## Тэсты і абнаўленне даных

```bash
cargo test --release
```

- `resources/symbols.txt` і `resources/ipa_map.tsv` павінны супадаць з `src/liltts/be_ipa_map.py`. Гэта правярае `tests/test_belarusian.py`.
- `data/dictionary.fst`: запусціце `tools/UpstreamExport.java` з JAR-файлам BelG2P у classpath, потым `be-phonemizer pack dictionary.tsv data/dictionary.fst`.
- `data/stresses-*.dawg2` і `data/stress_ml*` узятыя з BelVoice.

Пасля змены правілаў або слоўнікаў павялічце `frontend_version` у `src/liltts/text.py` і зноў запусціце `prepare`.

## Крыніцы і ліцэнзія

Пакет распаўсюджваецца паводле LGPL-3.0-only (`LICENSE.md`, `COPYING.GPL-3`). Ён зроблены з:

- [idegterov/belg2p-rs](https://github.com/idegterov/belg2p-rs), рэвізія `ca5a016`, LGPL-3.0: порт правілаў на Rust;
- [Belarus/BelG2P](https://github.com/Belarus/BelG2P), рэвізія `8196723`, LGPL-3.0, аўтар Алесь Булойчык: правілы вымаўлення;
- [Belarus/BelVoice](https://github.com/Belarus/BelVoice), LGPL-3.0: слоўнікі націскаў і мадэль StressML;
- [molind/uholas-tts](https://github.com/molind/uholas-tts), рэвізія `985cfc5`, MIT, аўтар Evgen Bodunov (`LICENSE-uholas`): нармалізацыя тэксту і яе тэсты. Сетка `data/gender.bin` навучана на GrammarDB, UD Belarusian HSE і беларускіх Вікіпедыях, CC BY-SA 4.0;
- [Belarus/GrammarDB](https://github.com/Belarus/GrammarDB), CC BY-SA 4.0: звесткі ў `data/dictionary.fst` і слоўніках націскаў.

Астатні код праекта застаецца пад Apache-2.0.
