# Справаздача аб навучанні — Small_BE_TTS_good

Падрабязны тэхнічны журнал поўнага пайплайна навучання беларускай TTS-мадэлі **`Small_BE_TTS_good`** (`liltts v2` + Rust `be-phonemizer` + `SmallFlowDecoder` + `Vocos 384×8`), завершанага **2026-12-27**.

---

## 1. Архітэктура і канфігурацыя мадэлі

- **Базавая архітэктура:** [`skypro1111/liltts`](https://github.com/skypro1111/liltts) **v2** (Apache-2.0).
- **Фанемізатар (frontend):** уласны **Rust `be-phonemizer` v0.2.0** (`./rust`, `frontend: "belg2p"`, **106 сімвалаў**, Mode B для гемінат `Cː`, выконваецца адзін раз на этапе `annotate`).
  - `frontend_fingerprint`: `91df4f79d18360a54f39e906d9340a06f00b0444e5e56e788b87caeb2bcf4e52`
  - `annotation_fingerprint`: `ac3c1e29635e45434ac20d256e1075fba1efb333ffa61ff9fea9da206fcb8412`
- **Фармат аўдыя:** `24,000 Hz`, mono, `hop = 256` (`93.75` фрэймаў/с), `analysis_fft_size = 1024`, `analysis_mel_bands = 80` (вакодэр прымае `100` mel-палос, `FFT = 1024`, `hop = 256`, `padding = "center"`).
- **Галасы:** `["MALE1", "FEMALE1"]` (`acoustic_voices: true`).
- **Лагічны націск (`--focus-strength`):** **выключаны** (`has_focus_word: false`). Звычайны лексічны націск у словах працуе праз Rust `be-phonemizer`.
- **Вакодэр:** кампактны **`Vocos 384×8` з нуля** (`VOCODER_KIND = "384x8"`, `VOCODER_INIT_PRETRAINED = False`).
- **Ліміты:** `max_tokens = 512`, `max_frames = 3000`.
- **ONNX інтэрфейс:**
  - `inputs`: `["tokens", "stress", "voice", "speed", "pitch_shift", "pitch_range"]` (`speed_per_symbol: true`)
  - `outputs`: `["audio", "durations"]`
  - `styles`: `[]`

### Параметры кампанентаў
| Кампанент | Параметры |
| --- | ---: |
| Acoustic (Looped Transformer v2: `width=192`, `heads=4`, `ff=640`, `conv=7`, `text=4×3`, `prosody=2×3`, `acoustic=5`, `timing=128`) | `4,593,221` *(у трэніроўцы з SF: `4,619,083` inference + `2,690,752` training-only)* |
| Coarse L1 `MelStage` (`256×4`, `mu` hint) | `1,663,588` |
| `SmallFlowDecoder` (Flow Matching, `--small`, разам з `mu_stage`) | `4,243,656` *(уласна flow: `2,580,068`)* |
| `Vocos 384×8` (wave stage) | `7,789,698` *(крытыкі MPD + MRD падчас трэніроўкі: `42,519,760`)* |
| **Фінальная inference-мадэль (`model.onnx` / `inference.pt`)** | **`16,626,577`** *(па справаздачы `finetune_gen`: `16,626,575`)* |

---

## 2. Датасэты і падрыхтоўка даных

### Крыніцы (~30.9 г сырых аўдыякліпаў)
1. **`MALE1` (`@DonarKir`):** `archivartaunik/kirori250k` (публічны HF рэпазіторый, `audio_part_0001`, `--max-male-hours 20`) → **23,602 кліпы (20.00 г)**.
2. **`FEMALE1` (аб'яднаны з дзвюх крыніц):**
   - read-only імпарт з `tiny-voca-be-advanced` → **1,768 кліпаў (5.05 г)**
   - `fosters/astryd_lindgren_braty_lvinae_sertsa_output_original` → **1,834 кліпы (5.84 г)** (`1,754 train / 40 val / 40 test`, `0` адхілена на `prepare`)
   - Разам `FEMALE1`: **~10.89 г**.

### Фінальныя спліты пасля `prepare` + `annotate` (Rust `be-phonemizer` + Mode B `wav2vec2-lv-60-espeak-cv-ft`)
- Усяго ў `features.tar` пасля зліцця (`+1,834` кліпы, `0` дублікатаў): **27,204 кліпы** (`26,928 train / 138 val / 138 test`), `0` радкоў `> 512` токенаў.
- **Прынята ў `annotate` (`annotations/` і `vocoder_data/`):**

| Спліт | Прынята | Адхілена | `MALE1` | `FEMALE1` | Гадзіны |
| --- | ---: | ---: | ---: | ---: | ---: |
| `train` | `22,050` | `4,878` | `18,796` | `3,254` | `26.43` |
| `validation` | `126` | `12` | `51` | `75` | `0.27` |
| `test` | `118` | `20` | `47` | `71` | `0.25` |
| **Усяго** | **`22,294`** | **`4,910`** | **`18,894`** | **`3,400`** | **`26.95`** |

- Прычыны адхілення ў `train` (могуць перакрывацца): `low_confidence: 3,382`, `weak_alignment: 2,217`, `vowels_not_voiced: 963`, `overlong_phone: 144`.
- **Timing probe (`ctc`):**
  - `FEMALE1`: `vowel_to_voiceless` (`flip_found: 0.8859`, `within_2_frames: 0.7651`, offset `0.485` фр.), `fricative_to_vowel` (`flip_found: 0.8852`, `within_2_frames: 0.9308`, offset `0.351` фр.).
  - `MALE1`: `vowel_to_voiceless` (`flip_found: 0.7759`, `within_2_frames: 0.7992`, offset `0.259` фр.), `fricative_to_vowel` (`flip_found: 0.6921`, `within_2_frames: 0.7926`, offset `1.41` фр.).
- **Балансіроўка галасоў:** `--oversample '{"female1_": 2}'` (`22,050 + 3,254 = 25,304` `train_utterances`). Праз тое, што кліпы `FEMALE1` у ~3.5× даўжэйшыя за `MALE1`, працягласць за эпоху блізкая да ~50/50.

### Хэшы датасэтаў (`checkpoints/acoustic/recipe.json`)
- `train`: `3bf5a216f7c81fdce104fe97855d8c35e7f63852ba32974b78879a661c9b6db2`
- `validation`: `ee7f5304bd98fbf802d5f402d791b98263f76cfa8aca8fe3a12564e455a675f4`

---

## 3. Храналогія этапаў і Modal Apps

Усе этапы навучання праведзены на **`L40S`** (`MODAL_TRAIN_GPU=L40S`), `annotate` — на `A10G`, `prepare` і `export` — на CPU.

| Этап | GPU / CPU | Працягласць | App ID | Ключавы вынік |
| --- | --- | --- | --- | --- |
| `prepare_female_extra.py` | CPU (16) | — | `ap-xsjTJUVV0irK4CTPgdRoX9` | `features_female_extra.tar` (`2.68 GB`, `1,834` кліпы, `0` адхілена) |
| `prepare` | CPU (16) | — | `ap-sjgWFg7s6hj1O4U7ELAnLi` | `raw_dataset_cache.tar` (`4.45 GB`), `features.tar` (`11.55 GB`) |
| `annotate` | A10G | `12 хв 34 с` | `ap-90aOIXm8XyCbUFikwyr2Jv` | Аб'яднаны `features.tar` (`14.23 GB`), `annotations/`, `vocoder_data/` (`26.95 г`) |
| `train_acoustic` (`0 → 60k`) | L40S | `3 г 39 хв 4 с` | `ap-YBFYJrvXeNlRA3D3FXLSrX` | `base_loss: 51.80 → 7.98`, val `g_mel: 0.5391` |
| `train_acoustic` (`--resume 60k → 85k`) | L40S | `~1 г 46 хв` | `ap-KRGzD6qj16HIPjxMKbiFt3` | Спынены на плато **`85,000`**; абраны замест `60k` для фінальнай звязкі |
| `train_vocoder` (`0 → 250k`) | L40S | `7 г 54 хв 52 с` | `ap-4bE0xI6R0AZ69YPgmt5Kw9` | **`held_out_mel: 3.6987 → 0.1549`** (`F: 0.1561`, `M: 0.1532`) |
| `train_head` (`0 → 15k`) | L40S | `17 хв 4 с` | `ap-JOIBQvhzbO7lL69I0Ekcar` | `all/head: 3.3998 → 0.8338` (best `0.8334` на `12.5k`) |
| `train_flow` (`0 → 40k`) | L40S | `46 хв 44 с` | `ap-Ay57y4i4Aen1Gwy1zEqEOI` | **`val_flow: 0.2651 → 0.1841`** |
| `finetune_gen` (`0 → 15k`) | L40S | `56 хв 43 с` | `ap-YA9MfOnxomTelMHxZ20eGr` | `held_out_mel: 0.9244 → 0.9057 (10k) → 0.9072 (15k)` |
| `export` | CPU (4) | `36 с` | `ap-PZeWFlwZbnbRWNwYhzNOyu` | `model.onnx` (`73.14 MB`), `model.json`, `inference.pt`, WAV |

*(Дапаможныя запускі: `ap-fCsEVua24jwoYrXqR8Crzk` і `ap-7wkwoRaapmHvYQJc0JBIrN` — адменены пры пераходзе H100 → L40S; `ap-8fPXllTQHMETxWBNd585Fs` — вылецеў на 51 с праз `bf16` у `torch.polar`, пасля чаго быў зроблены фікс; прэв'ю-сінтэзы: `ap-2kD1Mb26SH1DWA3Xyi4fMK` (60k SF), `ap-uHguuAp2yo99ODlOENLpyw` (85k SF), `ap-sr7XxWeerSulMOUzErwHuy` (Flow + Vocos 200k), `ap-kk1pYD987WTroeq6Gckbk6` (фінальныя 16 WAV).)*

---

## 4. Гіперпараметры і падрабязныя метрыкі

### 4.1. `train_acoustic` (Looped Transformer v2 + крытыкі)
- **Рэцэпт (`checkpoints/acoustic/recipe.json`):**
  - `frames_per_batch = 20000`, `batch_rows_limit = 64`, `bf16 = true`, `seed = 42`, `lazy_read = true`, `lazy_checks = true`
  - `learning_rate = 4e-4`, `warmup_steps = 1000`, экспаненцыяльны `rate_half_life = 30000` (на `60k`: `1.00e-4`, на `85k`: `5.61e-5`)
  - `gradient_limit = 10.0`, `oversample = {"female1_": 2}`, `vowels_forced_voiced = true`
  - Teacher forcing decay: `recorded_only_steps = 3000`, `recorded_fade_steps = 7000`, `recorded_share_final = 0.0`
  - Крытыкі: `adversarial_from = 8000`, `adversarial_share = 0.7`, `adversarial_fade_in = 3000`, `matching_weight = 30.0`, `adversarial_factor_limit = 2000.0`, `excerpt_samples = 8192`, `excerpts_per_row = 2`
  - Вагі loss: `timing: 1.0`, `pause_presence: 1.0`, `pitch_contour: 2.0`, `pitch_variation: 2.0`, `voiced_flag: 1.0`, `loudness: 1.0`, `loudness_variation: 0.0`, `auxiliary_mel: 2.0`, `spectrum: 2.0`, `mel_bands: 10.0`
- **Хуткасць на L40S:** `~9.4 step/s` (да ўключэння крытыкаў), `~4.0–4.3 step/s` (з крытыкамі).

#### Поўная траекторыя validation (`checkpoints/acoustic/metrics.jsonl`)
| Крок | Train `base` | Train `loss` | Train `pitch` (st) | Val `g_mel` | Val `g_spec` | Val `p_mel` | Val `p_spec` | Val `tim` | Val `p_acc` | Val `p_rat` | Val `pitch` (st) | Val `pvar` | Val `lvar` | Val `v_acc` | Val `f_rat` | Val `f_miss` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `5,000` | `9.45` | `9.45` | `2.65` | `0.4760` | `1.1265` | `0.6824` | `1.4779` | `0.0571` | `0.9560` | `0.997` | `2.695` | `1.008` | `0.928` | `0.9524` | `0.976` | `0.0763` |
| `8,000` | `9.63` | `9.63` | `2.49` | `0.4635` | `1.1018` | `0.6048` | `1.3424` | `0.0548` | `0.9500` | `0.949` | `2.535` | `1.015` | `0.927` | `0.9539` | `0.986` | `0.0740` |
| `10,000` | `10.89` | `43.24` | `2.64` | `0.5791` | `1.3554` | `0.6848` | `1.5189` | `0.0611` | `0.9342` | `1.211` | `2.757` | `1.009` | `0.943` | `0.9512` | `1.049` | `0.1080` |
| `15,000` | `10.73` | `35.83` | `2.52` | `0.6003` | `1.3772` | `0.6557` | `1.4661` | `0.0596` | `0.9463` | `1.013` | `2.589` | `1.049` | `0.936` | `0.9519` | `0.960` | `0.0880` |
| `20,000` | `9.94` | `22.64` | `2.36` | `0.5648` | `1.3191` | `0.6301` | `1.4295` | `0.0593` | `0.9524` | `0.975` | `2.494` | `1.004` | `0.931` | `0.9531` | `0.973` | `0.0801` |
| `25,000` | `9.47` | `16.09` | `2.19` | `0.5645` | `1.3357` | `0.6416` | `1.4748` | `0.0604` | `0.9489` | `0.997` | `2.467` | `1.064` | `0.932` | `0.9536` | `0.970` | `0.0774` |
| `30,000` | `9.10` | `13.10` | `2.14` | `0.5487` | `1.2837` | `0.5973` | `1.3723` | `0.0601` | `0.9465` | `1.006` | `2.396` | `0.997` | `0.940` | `0.9546` | `0.978` | `0.0755` |
| `35,000` | `8.72` | `11.17` | `1.94` | `0.5352` | `1.2482` | `0.5863` | `1.3404` | `0.0597` | `0.9510` | `0.980` | `2.455` | `1.008` | `0.948` | `0.9539` | `0.988` | `0.0718` |
| `40,000` | `8.54` | `10.80` | `1.82` | `0.5377` | `1.2410` | `0.5863` | `1.3284` | `0.0590` | `0.9499` | `0.954` | `2.383` | `0.948` | `0.939` | `0.9535` | `0.969` | `0.0724` |
| `45,000` | `8.27` | `10.20` | `1.72` | `0.5324` | `1.2307` | `0.6051` | `1.3586` | `0.0600` | `0.9386` | `0.976` | `2.410` | `1.033` | `0.952` | `0.9537` | `0.962` | `0.0771` |
| `50,000` | `8.18` | `10.15` | `1.66` | `0.5363` | `1.2434` | `0.5807` | `1.3295` | `0.0618` | `0.9488` | `0.934` | `2.420` | `1.037` | `0.958` | `0.9525` | `0.950` | `0.0866` |
| `55,000` | `8.06` | `9.81` | `1.59` | `0.5386` | `1.2471` | **`0.5802`** | **`1.3236`** | **`0.0585`** | `0.9410` | `1.008` | `2.528` | `1.047` | `0.951` | `0.9536` | `0.990` | `0.0791` |
| `60,000` | `7.98` | `9.47` | `1.59` | `0.5391` | `1.2355` | `0.6062` | `1.3558` | `0.0594` | `0.9430` | `0.999` | `2.488` | `1.037` | `0.959` | `0.9534` | `0.969` | `0.0816` |
| `65,000` | `7.86` | `9.30` | `1.51` | `0.5389` | `1.2413` | `0.5864` | `1.3338` | `0.0609` | `0.9398` | `1.010` | `2.527` | `1.058` | `0.956` | `0.9526` | `0.978` | `0.0892` |
| `70,000` | `7.76` | `8.98` | `1.48` | `0.5364` | `1.2374` | `0.5827` | `1.3237` | `0.0600` | `0.9418` | `0.992` | `2.477` | `1.030` | `0.956` | `0.9520` | `0.970` | `0.0839` |
| `75,000` | `7.75` | `9.05` | `1.50` | `0.5388` | `1.2332` | `0.6003` | `1.3448` | `0.0608` | `0.9431` | `0.969` | `2.542` | `1.039` | `0.958` | `0.9524` | `0.963` | `0.0858` |
| `80,000` | `7.70` | `9.03` | `1.45` | `0.5417` | `1.2371` | `0.6117` | `1.3634` | `0.0611` | `0.9482` | `0.980` | `2.470` | `1.018` | `0.956` | `0.9530` | `0.971` | `0.0807` |
| **`85,000`** | **`7.63`** | **`8.85`** | **`1.44`** | `0.5400` | `1.2367` | `0.6105` | `1.3645` | `0.0607` | `0.9399` | `0.978` | `2.477` | `1.024` | `0.959` | `0.9518` | `0.970` | `0.0814` |

*(Пасля `85k` назіралася плато / пачатак пераабучэння: train працягваў падаць, а validation пасля `55k–70k` стабілізаваўся. Пасля праслухоўвання 16 тэставых WAV `60k` vs `85k` для далейшых этапаў быў абраны **`85k`**.)*

---

### 4.2. `train_vocoder` (`Vocos 384×8` з нуля)
- **Параметры:** `steps = 250000`, `batch = 16`, `crop = 16384` samples, `lr = 5e-4` (cosine → `0`), `betas = (0.8, 0.9)`, `mrd = 0.1`, `mel = 45.0`, `seed = 7`, `train_clips = 22,050` (`26.4 г`), `held_clips = 244`.
- **Хуткасць на L40S:** `8.79 step/s`.
- **Поўная крывая `held_out_mel` (`checkpoints/vocoder-384x8/metrics.jsonl`):**

| Крок | `all` | `FEMALE1` | `MALE1` | Train `critic` | Train `adv` | Train `match` | Train `mel` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0` | `3.6987` | `4.5864` | `2.3764` | — | — | — | — |
| `10,000` | `0.2483` | `0.2531` | `0.2413` | `1.3131` | `2.0914` | `2.4408` | `0.2751` |
| `20,000` | `0.2276` | `0.2348` | `0.2168` | `1.2885` | `2.1262` | `2.5812` | `0.2269` |
| `30,000` | `0.2157` | `0.2233` | `0.2044` | `1.2952` | `2.1377` | `2.5898` | `0.2183` |
| `40,000` | `0.2055` | `0.2074` | `0.2028` | `1.3034` | `2.1031` | `2.5125` | `0.2105` |
| `50,000` | `0.1953` | `0.1976` | `0.1918` | `1.3208` | `2.0871` | `2.4719` | `0.2035` |
| `60,000` | `0.2034` | `0.2055` | `0.2002` | `1.3036` | `2.1103` | `2.5481` | `0.2010` |
| `70,000` | `0.1904` | `0.1953` | `0.1831` | `1.2943` | `2.1280` | `2.6098` | `0.1967` |
| `80,000` | `0.1868` | `0.1883` | `0.1847` | `1.3050` | `2.1235` | `2.6069` | `0.1960` |
| `90,000` | `0.1827` | `0.1844` | `0.1801` | `1.2785` | `2.1567` | `2.6826` | `0.1917` |
| `100,000` | `0.1810` | `0.1832` | `0.1778` | `1.2776` | `2.1588` | `2.6894` | `0.1891` |
| `110,000` | `0.1829` | `0.1859` | `0.1784` | `1.2653` | `2.1688` | `2.7411` | `0.1882` |
| `120,000` | `0.1763` | `0.1772` | `0.1749` | `1.2365` | `2.2063` | `2.8152` | `0.1851` |
| `130,000` | `0.1742` | `0.1751` | `0.1729` | `1.2635` | `2.1681` | `2.7468` | `0.1824` |
| `140,000` | `0.1736` | `0.1748` | `0.1719` | `1.2591` | `2.1758` | `2.7748` | `0.1816` |
| `150,000` | `0.1705` | `0.1724` | `0.1677` | `1.2348` | `2.2171` | `2.8436` | `0.1785` |
| `160,000` | `0.1702` | `0.1708` | `0.1693` | `1.2370` | `2.2095` | `2.8522` | `0.1751` |
| `170,000` | `0.1658` | `0.1668` | `0.1642` | `1.2453` | `2.1938` | `2.8029` | `0.1747` |
| `180,000` | `0.1637` | `0.1649` | `0.1620` | `1.2398` | `2.2024` | `2.8339` | `0.1722` |
| `190,000` | `0.1623` | `0.1643` | `0.1593` | `1.2223` | `2.2147` | `2.8606` | `0.1699` |
| `200,000` | `0.1622` | `0.1639` | `0.1598` | `1.2241` | `2.2117` | `2.8533` | `0.1675` |
| `210,000` | `0.1580` | `0.1596` | `0.1556` | `1.2231` | `2.2040` | `2.8445` | `0.1659` |
| `220,000` | `0.1575` | `0.1592` | `0.1551` | `1.2236` | `2.2106` | `2.8488` | `0.1640` |
| `230,000` | `0.1558` | `0.1569` | `0.1541` | `1.2341` | `2.1880` | `2.7981` | `0.1626` |
| `240,000` | `0.1551` | `0.1562` | `0.1534` | `1.2177` | `2.1990` | `2.8503` | `0.1634` |
| **`250,000`** | **`0.1549`** | **`0.1561`** | **`0.1532`** | `1.2075` | `2.2145` | `2.8857` | `0.1619` |

---

### 4.3. `train_head` (Coarse L1 `MelStage 256×4`)
- **Параметры:** `steps = 15000`, `head-prosody = own`, `batch-frames = 18000`, `max-batch = 64`, `eval-limit = 128`, `bf16`, `no-warmup`, `workers = 8`, `seed = 42`.
- **Хуткасць на L40S:** `15.33 step/s`.
- **Метрыкі:**
  - `0`: `all/head: 3.3998` *(эталон вакодэра `150k`: `0.1705`)*
  - `2,500`: `all/head: 0.8507`
  - `5,000`: `all/head: 0.8347`
  - `7,500`: `all/head: 0.8378`
  - `10,000`: `all/head: 0.8349`
  - `12,500`: **`all/head: 0.8334`**
  - `15,000`: **`all/head: 0.8338`** (train `mel_l1: 0.4944`)

---

### 4.4. `train_flow` (`SmallFlowDecoder`, `--small`)
- **Параметры:** `steps = 40000`, `--mu runs/head/head.pt`, `head-prosody = own`, `batch-frames = 18000`, `max-batch = 64`, `eval-limit = 128`, `bf16`, `no-warmup`, `workers = 8`, `seed = 42`.
- **Нормалізацыя:** `mel_mean = -2.0536`, `mel_std = 3.663`.
- **Хуткасць на L40S:** `14.47 step/s`.
- **Крывая `val_flow`:**

| Крок | `5k` | `10k` | `15k` | `20k` | `25k` | `30k` | `35k` | **`40k`** |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `val_flow` | `0.2651` | `0.2416` | `0.2162` | `0.2004` | `0.1906` | `0.1863` | `0.1845` | **`0.1841`** |

- Фінальны train `flow` (`40,000`): **`0.1567`**.

---

### 4.5. `finetune_gen` (GAN-давучванне `Vocos 384×8` на замарожаным Flow)
- **Параметры:** `steps = 15000`, `--flow-steps 10`, `--vocoder 384x8`, `--vocoder-init vocoder-0250000.pt`, `--critics vocoder-384x8/last.pt`, `head-prosody = own`, `batch-frames = 12000`, `max-batch = 32`, `eval-limit = 128`, `mrd = 0.5`, `ssim = 0`, `gvar = 0`, `lr = 1e-4`, `checkpoint-every = 5000`, `bf16`, `no-warmup`, `voice = MALE1`, `tags = ""`, `seed = 42`.
- **Хуткасць на L40S:** `4.60 step/s`.
- **Эталон замарожанага Flow (`held_out_head`):** `l1: 0.9063`, `structure: 0.4243`, `texture: 1.374`.
- **Крывая `held_out_mel`:**
  - `0`: `0.9244`
  - `5,000`: `0.9078`
  - `10,000`: **`0.9057`**
  - `15,000`: **`0.9072`** (train: `critic: 1.6148`, `adversarial: 3.0335`, `matching: 4.6675`, `wave_mel: 0.5811`, `head_mel: 0.5593`).

---

## 5. Тэхнічныя выпраўленні і асаблівасці

1. **`bf16` + `torch.polar` у `finetune_gen` (`src/liltts/network.py`):**
   - Пры `--bf16` autocast `log_magnitude.exp()` павышаўся да `float32`, а `phase` заставаўся `bfloat16`, што выклікала `RuntimeError: Expected both inputs to be Half, Float or Double tensors but got Float and BFloat16`.
   - **Фікс:** у `WaveStage.render()` і `WaveStage.waveforms()` абодва аргументы `torch.polar(...)` прыведзены да `.float()`.
2. **`BrokenProcessPool` на `liltts prepare` (Modal):**
   - `NUMBA_THREADING_LAYER=workqueue`, `NUMBA_CACHE_DIR=/tmp/numba_cache`, `MALLOC_ARENA_MAX=2` + `--workers 8` (fallback `8→4→2→1`).
3. **`kirori250k` спампоўка:** прамая батчавая спампоўка па шляхах з `metadata.csv` без `snapshot_download` / `list_repo_tree(recursive=True)` (пазбяганне `429`).
4. **Прэв'ю-заўвагі па `be-phonemizer` і тэмпу:**
   - `FEMALE1` кажа ў **1.4–2.2×** павольней за `MALE1` (спакойны аўдыякніжны стыль + доўгія паўзы).
   - У логу фанем адзначаны міжслоўныя асіміляцыі Mode B: `паслухаць цішыню → t͡sʲː`, `чакаць да → dː`, `хлебам і → m ɨ`.
5. **Кэш вобраза Modal:** абнаўленне `*.md` (напрыклад, `PROJECT_CONTEXT.md`) трапляла ў `.add_local_dir(REPO_ROOT, ...)` і перакампілявала Rust (`~30 с`) — пры далейшай працы варта дадаць `*.md` і `prepare_female_extra.py` у `ignore` у `train_modal.py`.
6. **`vocoder_train.py`:** `LISTEN = ("Mark", "Bill", "Daniel", "Alice")` не ўтрымлівае `MALE1`/`FEMALE1`, таму прамежкавыя wav у `clips-NNNNNNN/` прапускаліся без памылак (`evaluate()` і майлстоўны працавалі карэктна).

---

## 6. Захаваныя артэфакты

### Лакальна (`D:\Projekts\Small_BE_TTS_good\`)
- **Экспарт:**
  - `model.onnx` — **`73,136,964` bytes (73.14 MB)**
  - `model.json` — **`1,413` bytes**
- **Чэкпоінты (`checkpoints/`, ~327.6 MB):**
  - `checkpoints/inference.pt` (`63.54 MB`) — фінальная злучаная мадэль (`85k` + `SmallFlow` + `Vocos 384×8` GAN)
  - `checkpoints/config_be.json`
  - `checkpoints/acoustic/` — `inference.pt` (`17.68 MB`, `85k`), `last.pt` (`84.04 MB`, `85k`), `config.json`, `recipe.json`, `metrics.jsonl` (`1.97 MB`)
  - `checkpoints/head/head.pt` (`6.35 MB`)
  - `checkpoints/flow/flow.pt` (`32.42 MB`)
  - `checkpoints/vocoder-384x8/` — `vocoder-0250000.pt` (`29.74 MB`), `metrics.jsonl`
  - `checkpoints/vocoder_gan/` — `vocoder.pt` (`29.74 MB`), `head.pt` (`16.21 MB`), `last.pt` (`45.95 MB`)
- **Аўдыясэмплы (`samples/`):**
  - `samples/final/` — `sample_male1.wav` (`5.71 с`), `sample_female1.wav` (`9.70 с`)
  - `samples/final_8/` — **16 фінальных WAV** (`8` сказаў × `MALE1`/`FEMALE1`, `peak: 0.531–0.914`, `rms: 0.066–0.136`) + `manifest.json`
  - `samples/flow_preview/` — 16 WAV (`85k` + `Flow` + `Vocos 200k`, да GAN) + `manifest.json`
  - `samples/acoustic_check_85k/` — 16 WAV (`85k`, source-filter) + `manifest.json`
  - `samples/acoustic_check/` — 16 WAV (`60k`, source-filter) + `manifest.json`

### На Modal Volume `small-be-tts-good` (`/small_be_tts_good/`)
- Усе даныя і кэшы: `raw_dataset_cache.tar` (`4.45 GB`), `features.tar` (`14.23 GB`), `features_female_extra.tar` (`2.68 GB`), `annotations/`, `vocoder_data/`.
- Прамежкавыя чэкпоінты (не спампаваны лакальна): `runs/acoustic/step-{00008000,00020000,00040000,00060000,00080000}.pt`, `runs/vocoder-384x8/vocoder-{0050000,0100000,0150000,0200000}.pt`, `runs/vocoder-384x8/{last,prev}.pt` (па `604 MB`), `runs/vocoder_gan/clips-{005000,010000,015000}/`, `samples/flow_preview/preview_inference.pt`.

---

## 7. Каманды прайгравання пайплайна

```powershell
# 1. Падрыхтоўка даных
modal run --detach train_modal.py --stage prepare --max-male-hours 20
modal run --detach train_modal.py --stage annotate

# 2. Навучанне (паралельна на асобных L40S)
$env:MODAL_TRAIN_GPU='L40S'; modal run --detach train_modal.py --stage train_acoustic --acoustic-steps 85000 --female-oversample 2
$env:MODAL_TRAIN_GPU='L40S'; modal run --detach train_modal.py --stage train_vocoder --vocoder-steps 250000

# 3. Галовы (пасля train_acoustic; не залежаць ад фіналу train_vocoder)
$env:MODAL_TRAIN_GPU='L40S'; modal run --detach train_modal.py --stage train_head --head-steps 15000
$env:MODAL_TRAIN_GPU='L40S'; modal run --detach train_modal.py --stage train_flow --flow-steps 40000

# 4. GAN-давучванне (пасля train_vocoder і train_flow)
$env:MODAL_TRAIN_GPU='L40S'; modal run --detach train_modal.py --stage finetune_gen --gan-steps 15000

# 5. Экспарт і загрузка
modal run train_modal.py --stage export
modal volume get small-be-tts-good /small_be_tts_good/model.onnx ./model.onnx
modal volume get small-be-tts-good /small_be_tts_good/model.json ./model.json
```
