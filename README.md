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

## Лічбы, скароты і абрэвіятуры

Фанемізатар чытае толькі словы. Тэксты накшталт «15 чалавек», «5 руб.», «ЗША» этап `prepare` прапускае і запісвае з прычынай у `needs_normalization.jsonl` на Volume. Праверка (`needs_normalization`) перанесена з BelVoice на Rust.

Іх можа перапісаць словамі Gemini ([normalize_llm.py](src/liltts/normalize_llm.py)), але гэта **выключана**: такія тэксты пойдуць у Google. Каб уключыць, стварыце сакрэт `modal secret create gemini-api-key GEMINI_API_KEY=...` і пастаўце `NORMALIZE_WITH_GEMINI = True` у [train_modal.py](train_modal.py). Адказы захоўваюцца, таму кожны тэкст адпраўляецца адзін раз. Gemini не чуе запісу, таму частку адказаў варта параўнаць з аўдыя.

## Лакальнае тэставанне

```powershell
python -m pytest tests/test_belarusian.py -v
```
