# Small_BE_TTS_good

Беларуская мадэль сінтэзу маўлення на архітэктуры [`skypro1111/liltts`](https://github.com/skypro1111/liltts) (v2) з фанемізатарам **`BelG2P`**, перанесеным з `SmallBE_TTS_Advanced`.

## Датасэты

- **`MALE1` (`@DonarKir`):** [`archivartaunik/kirori250k`](https://huggingface.co/datasets/archivartaunik/kirori250k) (публічны HF-рэпазіторый: спампоўваецца па частках **`audio_part_0001..`** да **`--max-male-hours 20`** — ~20 гадзін, `24 kHz mono PCM_16`).
- **`FEMALE1` (~10.9 г):**
  - read-only імпарт са старога Modal volume `tiny-voca-be-advanced` (`1,768` кліпаў ≈ **5.05 г**);
  - [`fosters/astryd_lindgren_braty_lvinae_sertsa_output_original`](https://huggingface.co/datasets/fosters/astryd_lindgren_braty_lvinae_sertsa_output_original) (`1,834` кліпы ≈ **5.84 г**, падрыхтавана асобна ў `features_female_extra.tar` праз `prepare_female_extra.py`).

> Пры суадносінах ~20 г `MALE1` / ~10.9 г `FEMALE1` (~2:1) у `train_acoustic` па змаўчанні стаіць `--oversample '{"female1_": 2}'` (`--female-oversample 2`), што дае баланс ~50/50 без перавучвання. Усе `.pt` фічы захоўваюцца на Volume як `features.tar` (і `features_female_extra.tar`, які аўтаматычна зліваецца ў `annotate`).

## Архітэктура (~16.63M параметраў)

- **Фанемізатар:** `BelG2P` ([be_ipa_map.py](src/liltts/be_ipa_map.py) + [belg2p_backend.py](src/liltts/belg2p_backend.py)), 106 сімвалаў `BE_SYMBOLS`, Mode B для гемінат `Cː`.
- **Акустычная мадэль (Looped Transformer v2, 4.59M):** `text_loops=3` (`4×3=12`), `prosody_loops=3` (`2×3=6`), `acoustic_voices=true`.
- **Генератар v2:** `MelStage` (`256×4`, 1.66M) → `SmallFlowDecoder` (ConvNeXt, 10 Euler steps, 2.58M) → **кампактны `Vocos 384×8` з нуля** (7.79M) + GAN fine-tuning (`--mrd 0.5`).

## Запуск на Modal

### 0. Аднаразова стварыць сакрэт Hugging Face (для прыватнага `kirori250k`)

```powershell
modal secret create huggingface-secret HF_TOKEN=hf_ВАШ_ТОКЕН
```

### 1. Этапы пайплайна

```powershell
# ~20 г kirori250k + ~5 г FEMALE1 (можна змяніць праз --max-male-hours)
modal run --detach train_modal.py --stage prepare --max-male-hours 20

# BelG2P + Mode B выраўноўванне + пакаванне vocoder_data/audio.int16
modal run --detach train_modal.py --stage annotate

# Looped Transformer v2 акустыка (~50/50 баланс праз --female-oversample 2)
modal run --detach train_modal.py --stage train_acoustic --acoustic-steps 60000 --female-oversample 2

# Кампактны Vocos 384x8 з нуля (~31 г чыстага маўлення)
modal run --detach train_modal.py --stage train_vocoder --vocoder-steps 250000

# Coarse L1 MelStage
modal run --detach train_modal.py --stage train_head --head-steps 15000

# SmallFlowDecoder (2.58M ConvNeXt)
modal run --detach train_modal.py --stage train_flow --flow-steps 40000

# GAN fine-tuning Vocos 384x8 на замарожаным SmallFlow
modal run --detach train_modal.py --stage finetune_gen --gan-steps 15000

# Зборка, кантрольныя WAV і экспарт у ONNX
modal run train_modal.py --stage export

# Спампаваць вынік
modal volume get small-be-tts-good /small_be_tts_good/model.onnx ./model.onnx
modal volume get small-be-tts-good /small_be_tts_good/model.json ./model.json
```

## Перанос прасодыі з запісу (`dub`)

Чытае тэкст з працягласцямі, мелодыяй і гучнасцю рэферэнса, голасам мадэлі. Даўжыня выніку роўная даўжыні рэферэнса.

```powershell
$env:PYTHONPATH='src'; python -m liltts dub --checkpoint checkpoints/acoustic/inference.pt --vocoder checkpoints/inference.pt --reference in.wav --text "Тое, што сказана ў запісе." --voice FEMALE1 --output out.wav
```

- Тэкст павінен дакладна супадаць са сказаным: перанос пакадравы. Для перакладу з іншай мовы ёсць `--phrases` (ніжэй).
- Рэферэнс: адзін дыктар, без музыкі, да 32 с. Кавалак выбіраецца праз `--start` і `--end` (у секундах). Гук з відэа спачатку трэба выняць, напрыклад праз `ffmpeg`.
- Паўзы даўжэйшыя за 0,2 с ставяцца на межы слоў. Кароткія гукі без голасу ў паўзах (стук, удых) лічацца цішынёй.
- Каманда папярэджвае, калі тэкст не падобны да сказанага. Напалову правільны тэкст яна заўважае не заўсёды, а пры моцным шуме можа папярэдзіць дарма.
- `--pitch-span` мяняе размах мелодыі, `--pitch-offset` вышыню, `--loudness 0` пакідае гучнасць мадэлі. Без `--vocoder` гук ідзе наўпрост з source-filter.
- Патрэбныя `librosa` і `scipy`. Flow-галава тут не ўдзельнічае: яна ігнаруе чужы F0. Код: [dub.py](src/liltts/dub.py).

### Пераклад з іншай мовы (`--phrases`)

```powershell
$env:PYTHONPATH='src'; python -m liltts dub --phrases --checkpoint checkpoints/acoustic/inference.pt --vocoder checkpoints/inference.pt --reference english.wav --text-file translation.txt --voice FEMALE1 --output out.wav
```

- У файле кожная фраза запісу з новага радка. Запіс дзеліцца на столькі ж фраз па самых доўгіх паўзах (ад 0,13 с).
- З кожнай фразы бяруцца месца і даўжыня, вышыня, размах тону, гучнасць і рух тону ў канцы. Мелодыя складоў застаецца ад мадэлі, лагічны націск не пераносіцца.
- Тэмп мяняецца ў межах 0,8–1,25. Даўжэйшы пераклад заходзіць у паўзу пасля фразы, а калі і яе мала, паскараецца мацней, і каманда пра гэта піша.
- Вышыня і гучнасць адносныя: фраза параўноўваецца з астатнімі, таму для адной фразы яны не мяняюцца. Код: [dub_phrases.py](src/liltts/dub_phrases.py).

## Лагічны націск (`*слова*`)

Давучваецца з гатовай акустыкі (`runs/acoustic/last.pt`, крок 85 000). Старая мадэль не перазапісваецца: новыя прагоны ідуць у `runs/*-focus`, вынік — у `/small_be_tts_good/focus`.

Пазнакі ляжаць у [data/focus/focus.json](data/focus/focus.json) (`build_focus_labels.py --method prominence`) і адпраўляюцца на Modal з гэтага камп'ютара. Канфігурацыя: [config_be_focus.json](config_be_focus.json).

```powershell
$env:MODAL_TRAIN_GPU='L40S'

# 0. Неабавязкова: кароткі замер A10, L40S і H100 (па 400 крокаў, на Volume нічога не піша)
modal run train_modal.py --stage focus_bench

# 1. Акустыка 85k -> 105k
modal run --detach train_modal.py --stage focus_acoustic

# 2. Праверка на слых і ў лічбах, да платы за астатнія этапы
modal run train_modal.py --stage focus_samples
modal volume get small-be-tts-good /small_be_tts_good/focus/samples_acoustic ./samples/focus

# 3. Генератар і экспарт, калі вынік задавальняе
modal run --detach train_modal.py --stage focus_head      # спачатку толькі галава: праверце pitch_following і гук
modal run --detach train_modal.py --stage focus_flow      # для гатовай мадэлі не спатрэбіўся
modal run train_modal.py --stage focus_export             # патрабуе вынік focus_flow

# Неабавязкова: давучыць і вакодар, потым экспартаваць з ім
modal run --detach train_modal.py --stage focus_gan
modal run train_modal.py --stage focus_export --focus-vocoder vocoder_gan-focus

modal volume get small-be-tts-good /small_be_tts_good/focus/model.onnx ./model.onnx
modal volume get small-be-tts-good /small_be_tts_good/focus/model.json ./model.json
```

`focus_samples` ([focus_check.py](scripts/focus_check.py)) агучвае адны і тыя ж сказы з націскам на кожным слове па чарзе і паказвае, наколькі яно вышэйшае, гучнейшае і даўжэйшае, чым без націску. Каля нуля — мадэль пазнакі ігнаруе.

Галава і flow вучацца на копіях са змененым тонам ([bent_pitch.py](scripts/bent_pitch.py), `--head-prosody bent`): ранейшая галава ігнаравала зададзены тон, і націск губляўся ў канчатковым гуку. У логу ёсць `pitch_following`: 1 — галава цалкам слухае тон, 0 — ігнаруе (у ранейшай каля 0,07).

**Гатовая мадэль** ўжо стаіць у праекце: `model.onnx`, `model.json` і `checkpoints/inference.pt`. Ранейшая, без націску, ляжыць у `backup_before_focus/`; яна ж засталася на Volume, таму каманда `modal volume get …/model.onnx` вышэй верне старую мадэль. Складаецца з акустыкі `acoustic-focus`, галавы `head-focus` і ранейшых flow і вакодара: давучваць іх не спатрэбілася.

Слова ў зорачках падымае правіла `emphasise` у [network.py](src/liltts/network.py): ад 1,2 да 5 паўтонаў, роўна колькі трэба, каб яно вылучалася. Звычайная сіла 1,0, межы 0–3. Сказы без зорачак правіла не мяняе.

У ONNX дадаюцца ўваходы `focus` `[1, tokens]` (1 — сімвалы вылучанага слова, 0 — астатнія, -1 усюды — мадэль выбірае сама) і `focus_strength` `[1]`. У `liltts speak` ёсць `--focus-strength` і `--no-auto-focus`.

### Эмоцыі (галасы pl-pl-tutor-5 і uk-ua-advisor-2)

Давучваецца з `runs/acoustic-focus` (крок 105 000) на гэтых двух галасах датасэта `belarusian-emotional-speech` (22 тэгі эмоцый, нейтральныя фразы ідуць без тэга). Каб мадэль не забыла `MALE1` і `FEMALE1`, `emotion_annotate` дадае па 3 гадзіны іх запісаў. Гатовая мадэль не перазапісваецца: даныя ляжаць у `/small_be_tts_good/emotion`, прагон — у `runs/acoustic-emotion`.

```powershell
$env:MODAL_TRAIN_GPU='L40S'
python scripts/upload_emotional_speech.py D:/Projekts/BE_emotional_dataset/dataset   # адразу на Modal, без лакальных копій
modal run --detach train_modal.py --stage emotion_prepare
modal run --detach train_modal.py --stage emotion_annotate
modal run train_modal.py --stage emotion_trial        # 300 крокаў на L40S і H100: хуткасць і кошт; на Volume нічога не піша
modal run --detach train_modal.py --stage emotion_acoustic
modal volume get small-be-tts-good /small_be_tts_good/runs/acoustic-emotion/samples ./samples/emotion
modal run --detach train_modal.py --stage emotion_head      # чысты гук: галава, потым сэмплы ўсёй мадэлі ў runs/head-emotion
modal run --detach train_modal.py --stage emotion_vocoder     # вакодар на запісах новых галасоў; можна разам з emotion_head
modal run --detach train_modal.py --stage emotion_generator   # flow і фінальны файнцюн вакодара, сэмплы ў runs/vocoder_gan-emotion
```

Галава давучваецца з `runs/head-focus`. Без `emotion_generator` гук сіплы і металічны: ранейшыя flow і вакодар не чулі новых галасоў і эмоцый. [scripts/train_tempo.py](scripts/train_tempo.py) пасля гэтага вучыць толькі тэмп і паўзы эмоцый: без гуку і відэакарты, некалькі хвілін на працэсары; калі вынік пакласці ў `runs/acoustic-emotion/inference_tempo.pt`, яго возьме `emotion_generator`; галава, flow і вакодар застаюцца тыя самыя. Звычайная сіла эмоцыі 1,5 (`STYLE_STRENGTH` у [speak.py](src/liltts/speak.py), у `liltts speak` — `--style-strength`): 1 — сярэдняя ў запісах, межы 0–4, пасля 2 магчымыя скажэнні. У ONNX сілу перадае той, хто выклікае мадэль; звычайная запісана ў `model.json`.

## Лічбы, скароты і абрэвіятуры

**Пры агучванні** (`app.py`, `liltts speak`, `liltts dub`) яны самі разгортваюцца ў словы: «У 2024 годзе каля 15 чалавек» → «У дзве тысячы дваццаць чацвёртым годзе каля пятнаццаці чалавек». Гэта робіць сам фанемайзер на Rust, таму `phonemize` і `text_to_belg2p_ipa` таксама прымаюць такі тэкст. `app.py` паказвае, як ён прачытаны. Правілы ўзяты з [uholas-tts](https://github.com/molind/uholas-tts) і перанесены на Rust, падрабязнасці ў [rust/README.md](rust/README.md). У Python гэта `normalize_text`, выключыць можна праз `normalize=False`.

**Пры падрыхтоўцы датасэта** нічога не разгортваецца, бо дыктар мог прачытаць іначай (`annotate` бярэ тэкст з `normalize=False`):

Фанемізатар чытае толькі словы. Тэксты накшталт «15 чалавек», «5 руб.», «ЗША» этап `prepare` прапускае і запісвае з прычынай у `needs_normalization.jsonl` на Volume. Праверка (`needs_normalization`) перанесена з BelVoice на Rust.

Іх можа перапісаць словамі Gemini ([normalize_llm.py](src/liltts/normalize_llm.py)), але гэта **выключана**: такія тэксты пойдуць у Google. Каб уключыць, стварыце сакрэт `modal secret create gemini-api-key GEMINI_API_KEY=...` і пастаўце `NORMALIZE_WITH_GEMINI = True` у [train_modal.py](train_modal.py). Адказы захоўваюцца, таму кожны тэкст адпраўляецца адзін раз. Gemini не чуе запісу, таму частку адказаў варта параўнаць з аўдыя.

## Лакальнае тэставанне

```powershell
python -m pytest tests/test_belarusian.py tests/test_focus_labels.py tests/test_focus_training.py -v
```
