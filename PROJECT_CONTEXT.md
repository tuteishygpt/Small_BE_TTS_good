# PROJECT_CONTEXT — Small_BE_TTS_good

Кантэкст праекту (абноўлена 2026-12-26).

## Прынятыя рашэнні
- **Базавая архітэктура:** [`skypro1111/liltts`](https://github.com/skypro1111/liltts) **v2** (Apache-2.0).
- **Фанемізатар:** уласны **Rust `be-phonemizer`** (`./rust`, 106 сімвалаў `BE_SYMBOLS`, Mode B для гемінат `Cː`, выконваецца **адзін раз** на этапе `annotate`).
- **Нармалізацыя:** фанемайзер `be-phonemizer` 0.4.1 сам разгортвае ў словы лічбы, даты, скароты, абрэвіятуры і лацінку (выключаецца праз `normalize=False`, перанос з `molind/uholas-tts`, MIT). Для датасэта `prepare` такія тэксты па-ранейшаму прапускае (`needs_normalization`), а `annotate` нармалізацыю не ўжывае.
- **Вакодэр:** кампактны **`Vocos 384×8` з нуля** (`VOCODER_KIND = "384x8"`, `VOCODER_INIT_PRETRAINED = False`).
- **Датасэты (~30.9 гадзін):**
  - **`MALE1` (`@DonarKir`):** `archivartaunik/kirori250k` (публічны HF рэпазіторый, `audio_part_0001`, ліміт **`--max-male-hours 20`** → **23,602 кліпы, 20.00 г**, ужо `24 kHz mono PCM_16`).
  - **`FEMALE1`:**
    1. read-only імпарт з `tiny-voca-be-advanced` (**1,768 кліпаў, 5.05 г**)
    2. `fosters/astryd_lindgren_braty_lvinae_sertsa_output_original` (**1,834 кліпы, 5.84 г**, 0 адхілена — **ужо гатова** ў `/vol/small_be_tts_good/features_female_extra.tar`, 2.68 GB)
    - Разам `FEMALE1`: **~10.89 г**.
- **Балансіроўка галасоў:** `--oversample '{"female1_": 2}'` (`--female-oversample 2`) → баланс ~50/50 + `--lazy-read`.
- **Асобны Modal volume:** `small-be-tts-good` (`/vol/small_be_tts_good`). Стары `tiny-voca-be-advanced` толькі read-only.
- **Кэш сырога аўдыя / фіч на Volume:** `raw_dataset_cache.tar` (4.45 GB), `features.tar` (**14.23 GB**, ужо аб'яднаны з `features_female_extra.tar`), `features_female_extra.tar` (2.68 GB, захаваны як копія), `annotations/`, `vocoder_data/` (`audio.int16`, `index.npz`, `index.json`).

## Пацверджаныя параметры мадэлі (`config_be.json`)
| Кампанент | Параметры |
| --- | ---: |
| Acoustic (Looped v2: `text_loops=3`, `prosody_loops=3`, `acoustic_voices=true`) | `4,593,221` |
| MelStage (`256×4`, coarse L1 hint `mu`) | `1,663,588` |
| SmallFlowDecoder (разам з `mu_stage`) | `4,243,656` |
| Vocos `384×8` | `7,789,698` |
| **Усяго (v2 з `384×8`)** | **`16,626,575`** |

## Бягучы статус (2026-12-27 03:35 — ПАЙПЛАЙН ГАТОВЫ)
- `prepare_female_extra.py` (`features_female_extra.tar`): **ГАТОВА** (2.68 GB, 1,754 train / 40 val / 40 test, 5.84 г, 0 адхілена). App: `ap-xsjTJUVV0irK4CTPgdRoX9`.
- `raw_dataset_cache.tar` (`MALE1` 20.00 г / 23,602 кліпы + стары `FEMALE1` 5.05 г / 1,768 кліпаў): **ГАТОВА** (4.45 GB на Volume `small-be-tts-good`, 0 прапушчаных WAV).
- `prepare` (`features.tar`): **ГАТОВА** (11.55 GB -> **14.23 GB пасля зліцця** ў `annotate`, разам 27,204 кліпы: 26,928 train / 138 val / 138 test). App: `ap-sjgWFg7s6hj1O4U7ELAnLi`.
- `annotate` (`annotations/` + `vocoder_data/`): **ГАТОВА** за 12 хв 34 с (A10G). App: `ap-90aOIXm8XyCbUFikwyr2Jv`.
  - Прынята ўсяго: **22,294 кліпы (26.95 г)** (`train`: 22,050 — `MALE1: 18,796`, `FEMALE1: 3,254`; `val`: 126; `test`: 118; `4,910` адхілена).
- `train_acoustic` (`runs/acoustic/`): **ГАТОВА** (L40S, `--female-oversample 2`, узяты **`85k`**).
  - `0 → 60k`: 3 г 39 хв 4 с (`ap-YBFYJrvXeNlRA3D3FXLSrX`).
  - `60k → 85k` (resume, спынены на плато): `ap-KRGzD6qj16HIPjxMKbiFt3`.
  - `inference.pt` і `last.pt` на Volume — **крок `85,000`** (захаваны таксама `8k`, `20k`, `40k`, `60k`, `80k`).
- `train_head` (`runs/head/head.pt`): **ГАТОВА** за 17 хв 4 с (L40S, 15,000 крокаў, `1,663,588` params, `all/head: 0.8338`, best `0.8334` на 12.5k). App: `ap-JOIBQvhzbO7lL69I0Ekcar`.
- `train_flow` (`runs/flow/flow.pt`): **ГАТОВА** за 46 хв 44 с (L40S, 40,000 крокаў, `2,580,068` params, `val_flow: 0.2651 → 0.1841`). App: `ap-Ay57y4i4Aen1Gwy1zEqEOI`.
- `train_vocoder` (`runs/vocoder-384x8/`): **ГАТОВА** за 7 г 54 хв 52 с (L40S, 250,000 крокаў, `Vocos 384x8`, **`held_out_mel: 3.6987 → 0.1549`**, `FEMALE1: 0.1561`, `MALE1: 0.1532`). App: `ap-4bE0xI6R0AZ69YPgmt5Kw9`.
- `finetune_gen` (`runs/vocoder_gan/`): **ГАТОВА** за 56 хв 43 с (L40S, 15,000 крокаў, `--mrd 0.5`, `--flow-steps 10`, `held_out_mel: 0.9244 → 0.9057 (10k) → 0.9072 (15k)`, train `wave_mel: 0.5811`). App: `ap-YA9MfOnxomTelMHxZ20eGr`.
  - **Фікс `bf16`:** у `src/liltts/network.py` (`render` і `waveforms`) аргументы `torch.polar(...)` прыведзены да `.float()`, каб пад `bfloat16` autocast не было `Float and BFloat16`.
- `export`: **ГАТОВА** за 36 с (CPU). App: `ap-PZeWFlwZbnbRWNwYhzNOyu`.
  - `/vol/small_be_tts_good/inference.pt`: **`16,626,577` params** (step `85,000`)
  - **`model.onnx`**: **`73,136,964` bytes (73.14 MB)** — спампавана лакальна
  - **`model.json`**: **`1,413` bytes** — спампавана лакальна
  - Фінальныя сэмплы: `samples/final/sample_male1.wav` (`5.71 s`), `samples/final/sample_female1.wav` (`9.70 s`).
  - Дадатковыя наборы параўнання: `samples/acoustic_check/` (60k SF), `samples/acoustic_check_85k/` (85k SF), `samples/flow_preview/` (85k + Flow + Vocos 200k).
- Вырашэнне `BrokenProcessPool` на Modal: `NUMBA_THREADING_LAYER=workqueue`, `NUMBA_CACHE_DIR=/tmp/numba_cache`, `MALLOC_ARENA_MAX=2` + `--workers 8` (з fallback `8→4→2→1`).

## Важныя тэхнічныя нататкі (ужо выпраўлена)
- **`liltts prepare` на Modal:** выкарыстоўваць `--workers 8` (пры `--workers 16` падаў `BrokenProcessPool` праз `mp_context="spawn"`).
- **`kirori250k` спампоўка:** прамая батчавая спампоўка па шляхах з `metadata.csv` без `snapshot_download` / `list_repo_tree(recursive=True)` (інакш `429 Too Many Requests`).
- **`train_modal.py` у `ignore`:** дададзены ў `.add_local_dir(..., ignore=[...])`, каб будучыя праўкі скрыпта не перакампілявалі Rust.
- **Прыватны/публічны статус:** `kirori250k` і `astryd_lindgren_braty_lvinae_sertsa_output_original` публічныя (`HF_TOKEN` не патрабуецца, але апцыянальна паскарае спампоўку).
