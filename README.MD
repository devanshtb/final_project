# 🍱 Japan Food App

A full-stack AI-powered Japanese food label analysis platform built with Streamlit. Supports two user roles — **Consumer** (personal nutrition analysis) and **Business** (Japan market readiness portal) — from a single application running on one port.

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Running the App](#running-the-app)
- [How It Works](#how-it-works)
  - [Consumer Flow](#consumer-flow)
  - [Business Flow](#business-flow)
- [Module Reference](#module-reference)
- [Data Files](#data-files)
- [Environment Variables](#environment-variables)
- [Configuration](#configuration)
- [Known Limitations](#known-limitations)

---

## Overview

Japan Food App solves two problems in one codebase:

**For consumers:** Upload a photo of any Japanese food label and instantly get allergen detection, diet classification (vegan / keto / diabetic-friendly), a personalised health score based on your body profile, and smart food pairing recommendations.

**For businesses:** Upload a Japanese product label and get a full market readiness assessment — OCR via Qwen2.5-VL, regulatory compliance checking against Japanese Agricultural Standards (JAS) and the Consumer Affairs Agency (CAA) Food Labelling Act, competitor benchmarking against 50 verified Japanese products across 10 categories, and AI-generated improvement suggestions via Groq (llama-3.3-70b-versatile).

Both roles share a single authentication system and a single Streamlit process. Role-based routing gates each user to their relevant feature set.

---

## Features

### Consumer Role
- Japanese food label OCR (lightweight model)
- Allergen detection — all 28 Japanese allergens (7 mandatory + 21 recommended)
- Food additive detection with risk tier classification (benign / caution / avoid)
- Diet classification — Vegan, Vegetarian, Keto, Diabetic-Friendly with reasons
- Personalised health score (0–100, grade A–F) using USDA DRI profile
- DRI (Dietary Reference Intake) calculator — EER formula, macros, vitamins, minerals
- Smart food pairing with L2 distance scoring, Pareto front ranking, diet compatibility bonus
- Purchase intent feedback capture
- Macronutrient pie chart and DRI comparison bar chart

### Business Role
- Qwen2.5-VL-7B OCR with 4-bit NF4 quantization and Flash Attention 2
- Multi-pass inference — main OCR + focused second pass + 4 structured JSON prompts
- OpenCV image preprocessing — deskew (Hough lines), CLAHE, unsharp mask, denoising
- Regulatory compliance checker (JAS / CAA Food Labelling Act 2015)
- Competitor benchmarking — per-100g normalised comparison against 50 verified products
- Market Readiness Score (A–F, 0–100) with three weighted components
- AI improvement suggestions via Groq LLM with rule-based fallback
- Recycling mark and certification symbol detection
- Hallucination guard — validated company field extraction with fake-value detection

### Shared
- Role-based access control — consumer and business features fully isolated
- Single port (8501) — one `streamlit run app.py`
- Shared user store (`shared_data/users.csv`) with file locking for concurrent writes
- Live registration form validation — username, display name, password strength
- Logout button in navigation bar

---

## Tech Stack

| Layer | Technology |
|---|---|
| Web framework | Streamlit |
| Vision-Language Model | Qwen2.5-VL-7B-Instruct |
| Model quantization | BitsAndBytes (4-bit NF4, double quantization) |
| Attention optimization | Flash Attention 2 (A100/H100) |
| LLM suggestions | Groq API — llama-3.3-70b-versatile |
| Image processing | OpenCV, Pillow |
| Data manipulation | Pandas |
| Charts | Matplotlib |
| Deep learning | PyTorch, HuggingFace Transformers |
| Storage | CSV files with fcntl file locking |
| Password hashing | hashlib SHA-256 |

---

## Project Structure

```
japan_food_app/
│
├── app.py                              # Single entry point — router, auth, nav bar
│
├── shared/
│   ├── auth.py                         # register_user, login_user, update_user_profile
│   └── storage.py                      # save_image, save_record, save_behavior
│
├── consumer/
│   ├── pages.py                        # All 4 consumer pages + smart pairing UI
│   └── services/
│       ├── ocr.py                      # Lightweight label OCR
│       ├── detection.py                # Allergen + additive detection
│       ├── diet.py                     # Vegan / Keto / Diabetic classifier
│       ├── dri.py                      # USDA DRI calculator (EER, macros, vitamins)
│       ├── health_score.py             # Personalised 100-point health scoring
│       └── smart_pairing.py            # L2 distance + Pareto front pairing
│
├── business/
│   ├── pages.py                        # Upload page + results page (3 tabs)
│   └── services/
│       ├── ocr.py                      # Qwen2.5-VL pipeline, merge helpers, validation
│       ├── _label_field_extractor.py   # Regex parser for non-nutrition label fields
│       ├── extractor.py                # Nutrition + allergen extraction from OCR text
│       ├── translator.py               # Japanese → English ingredient dictionary
│       ├── classifier.py               # Rule-based health classification
│       ├── compliance.py               # JAS / CAA compliance checker
│       ├── benchmarking.py             # Per-100g competitor benchmarking
│       ├── suggestions.py              # Groq LLM suggestions with fallback
│       ├── readiness.py                # Market Readiness Score (A–F)
│       └── symbol_detector.py          # Recycling mark + certification detection
│
├── data/
│   ├── allergen_master.csv             # 28 Japanese allergens with canonical names
│   ├── allergen_tokens.csv             # Token → allergen_id mapping
│   ├── ingredient_sources.csv          # Ingredient → allergen_id mapping
│   ├── japanese_food_additives.csv     # Additive database with IDs and notes
│   ├── food_products_cleaned.csv       # Product database for smart pairing
│   ├── diet_blocklists.json            # Vegan / keto / diabetic ingredient lists
│   ├── product_database.json           # 50 verified competitor products (10 categories)
│   ├── scan_records.csv                # Consumer scan history (auto-created)
│   ├── purchase_behavior.csv           # Consumer purchase intent data (auto-created)
│   └── images/                         # Saved label images (auto-created)
│
└── shared_data/
    └── users.csv                       # User accounts — both roles (auto-created)
```

---

## Installation

### Requirements

- Python 3.9 or higher
- CUDA-capable GPU recommended for the business role (Qwen2.5-VL-7B)
  - Minimum: T4 (16GB VRAM) — uses 4-bit NF4 quantization (~6.5GB)
  - Recommended: A100/H100 — enables Flash Attention 2 for ~40% faster inference
- Consumer role works on CPU (lightweight OCR model)

### Steps

**1. Clone the repository**

```bash
git clone https://github.com/your-username/japan-food-app.git
cd japan-food-app
```

**2. Create a virtual environment**

```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

Key packages required:

```
streamlit
torch
transformers
bitsandbytes
qwen-vl-utils
opencv-python
Pillow
pandas
matplotlib
groq
```

**4. Set up the Groq API key** (optional — fallback works without it)

```bash
export GROQ_API_KEY=your_key_here
```

Get a free key at [console.groq.com](https://console.groq.com) — no credit card required.

**5. Verify data files are in place**

The `data/` folder should contain the CSV and JSON reference files listed in [Data Files](#data-files). The app auto-creates `shared_data/users.csv`, `data/scan_records.csv`, `data/purchase_behavior.csv`, and `data/images/` on first run.

---

## Running the App

```bash
streamlit run app.py
```

The app starts on `http://localhost:8501`.

To run on a specific port:

```bash
streamlit run app.py --server.port 8080
```

To expose publicly (e.g. on a cloud VM):

```bash
streamlit run app.py --server.address 0.0.0.0
```

---

## How It Works

### Consumer Flow

```
Register (Consumer role)
    ↓  body profile collected (sex, age, height, weight, activity)
    ↓  DRI calculated immediately and stored in session
Login
    ↓  DRI restored from stored profile

Upload Page
    ↓  user uploads food label image
    ↓  extract_label()        → OCR → structured nutrition + ingredients
    ↓  analyze_ingredients()  → allergens list + additives list
    ↓  classify_diet()        → vegan / vegetarian / keto / diabetic
    ↓  compute_health_score() → 0-100 score, A-F grade
    ↓  save_image()           → permanent copy in data/images/
    ↓  save_record()          → row appended to scan_records.csv

Results Page
    ↓  allergens, additives, health card, 4 diet cards
    ↓  nutrition table + macronutrient pie chart
    ↓  DRI comparison bar chart (personalised to user's body profile)

Pairing Page (optional)
    ↓  smart_pair() → L2 distance gap analysis + Pareto front ranking
    ↓  top complementary products ranked by composite score

Feedback Page
    ↓  will_buy? + paired product selected?
    ↓  save_behavior() → row appended to purchase_behavior.csv
```

**Health Score breakdown (100 points total):**

| Section | Points | What it measures |
|---|---|---|
| Ingredient quality | 30 | Red-flag ingredients in top positions, positive ingredients |
| Macronutrient balance | 30 | Sugar, saturated fat, fibre, protein vs DRI |
| Sodium | 20 | % of daily DRI sodium AI |
| Additive risk | 20 | Tiered: benign (0pts off) / caution (-3) / avoid (-8) |

---

### Business Flow

```
Register (Business role)
    ↓  no body profile required
Login
    ↓  routed directly to business upload

Upload Page — 7-step pipeline
    Step 1   preprocess_label_image()   OpenCV: deskew + CLAHE + unsharp mask
    Step 1   load_qwen_model()          4-bit NF4 quantized Qwen2.5-VL-7B (cached)
    Step 1   run_ocr()                  main pass — structured text with section headers
    Step 1b  focused_pass()             second pass if recycling or company missed
    Step 1c  run_json_ocr()             4 JSON prompts: company / recycling / claims / allergens
    Step 2   extract_nutrition()        regex parser → NutritionData dataclass
    Step 3   extract_label_fields()     regex parser → all non-nutrition fields
             merge_json_into_fields()   JSON OCR overrides where higher confidence
             _validate_company_fields() strips hallucinated values
    Step 4   detect_all_symbols()       OpenCV + Qwen for recycling marks + certifications
    Step 5   translate_ingredients()    Japanese → English dictionary lookup
    Step 6   classify_health()          rule-based threshold scoring
    Step 7   run_compliance_check()     JAS + CAA standard checks
             detect_category()          keyword + nutrition heuristics
             benchmark()               per-100g comparison vs 50 verified products
             generate_suggestions()     Groq LLM or rule-based fallback
             compute_readiness()        A-F grade, 0-100 score

Results Page
    ↓  Market Readiness card (A-F grade + component bars + top actions)
    ↓  Nutrition table + allergens + ingredients + label information + symbols

    Tab 1 — Compliance Validator
        ↓  per-standard score badges + error / warning / info cards

    Tab 2 — Competitor Benchmarking  [LIVE UPDATE]
        ↓  10 category cards → select one → benchmark re-runs
        ↓  readiness grade updates immediately on category select
        ↓  comparison table vs 5 verified peer products

    Tab 3 — Improvement Suggestions
        ↓  Groq LLM suggestions grouped by priority: High / Medium / Low
```

**Market Readiness Score breakdown (100 points total):**

| Component | Points | Basis |
|---|---|---|
| Regulatory compliance | 50 | -8 per error, -3 per warning |
| Competitive position | 30 | Percentile rank vs category peers |
| Label quality | 20 | -5 per high priority issue, -2 per medium |

**Grade thresholds:** A ≥ 90 · B ≥ 75 · C ≥ 60 · D ≥ 45 · F < 45

---

## Module Reference

### shared/auth.py

| Function | Description |
|---|---|
| `register_user(...)` | Validates inputs, checks uniqueness, hashes password, appends to CSV |
| `login_user(username, password)` | SHA-256 hash comparison, returns full user dict including role |
| `update_user_profile(user_id, updates)` | Rewrites entire CSV with one row updated |
| `get_user_by_id(user_id)` | Linear scan, returns user dict or None |

### shared/storage.py

| Function | Description |
|---|---|
| `save_image(source_path)` | Copies to `data/images/` with UUID filename, returns new path |
| `save_record(...)` | Appends scan result row to `scan_records.csv`, returns scan_id |
| `save_behavior(...)` | Appends purchase intent row to `purchase_behavior.csv`, returns behavior_id |

### consumer/services/

| File | Key function | What it does |
|---|---|---|
| `detection.py` | `analyze_ingredients(text)` | Returns allergens list + additives list using token matching against CSV lookup tables |
| `diet.py` | `classify_diet(ingredients, nutrition, allergens)` | Returns 4-category dict: vegan / vegetarian / keto / diabetic, each with status + reasons |
| `dri.py` | `calculate_dri(sex, age, weight_kg, height_cm, activity, ...)` | EER formula → full DRI profile with macros, vitamins, minerals |
| `health_score.py` | `compute_health_score(ingredients, nutrition, additives, dri_raw)` | 4-section 100-point score with grade, verdict, flags, boosts |
| `smart_pairing.py` | `smart_pair(...)` | L2 distance gap scoring + Pareto front ranking of complementary products |

### business/services/

| File | Key function | What it does |
|---|---|---|
| `ocr.py` | `load_qwen_model()` | Loads Qwen2.5-VL-7B with NF4 quantization, cached for app lifetime |
| `ocr.py` | `run_ocr(image, model, processor)` | Main OCR pass, returns structured text |
| `ocr.py` | `run_json_ocr(image, model, processor)` | 4 JSON-output prompts for structured field extraction |
| `ocr.py` | `merge_json_into_fields(label_fields, json_results)` | Merges JSON OCR into text-OCR result, JSON wins on higher-confidence fields |
| `ocr.py` | `_validate_company_fields(label_fields)` | Strips hallucinated values matching known few-shot examples |
| `_label_field_extractor.py` | `extract_label_fields(raw_text)` | Pure regex parser — product name, manufacturer, expiry, claims, warnings, recycling |
| `extractor.py` | `extract_nutrition(raw_text)` | Regex parser for 栄養成分表示 section → NutritionData dataclass |
| `compliance.py` | `run_compliance_check(nutrition_dict)` | JAS + CAA standard checks → dict of ComplianceReport objects |
| `benchmarking.py` | `benchmark(nutrition_dict, category)` | Per-100g comparison vs PRODUCT_DATABASE peers → percentile + strengths/weaknesses |
| `benchmarking.py` | `detect_category(nutrition_dict, ingredients_text)` | Keyword + nutrition heuristic category detection |
| `suggestions.py` | `generate_suggestions(nutrition_dict, bench_report, compliance_reports)` | Groq LLM suggestions with rule-based fallback |
| `readiness.py` | `compute_readiness(compliance_reports, bench_report, suggestions, bench_confirmed)` | A-F grade + 0-100 score from 3 weighted components |

---

## Data Files

All reference data lives in the `data/` folder.

| File | Description | Used by |
|---|---|---|
| `allergen_master.csv` | 28 allergens with allergen_id and canonical English name | `detection.py`, `consumer/pages.py` |
| `allergen_tokens.csv` | Japanese / English tokens → allergen_id | `detection.py` |
| `ingredient_sources.csv` | Ingredient names → allergen_id (supplementary) | `detection.py` |
| `japanese_food_additives.csv` | Additive database with additive_id, name, safety notes | `detection.py` |
| `food_products_cleaned.csv` | ~2000 Japanese food products for smart pairing | `consumer/pages.py` |
| `diet_blocklists.json` | Ingredient blocklists for vegan / keto / diabetic classification | `diet.py` |
| `product_database.json` | 50 verified competitor products across 10 categories, all per-100g values sourced from Open Food Facts | `benchmarking.py` |
| `scan_records.csv` | Auto-created. One row per consumer scan | `storage.py` |
| `purchase_behavior.csv` | Auto-created. One row per feedback submission | `storage.py` |
| `images/` | Auto-created. Saved label images (UUID filenames) | `storage.py` |

### Product Database Categories (`product_database.json`)

| Category key | Label | Products |
|---|---|---|
| `instant_noodles` | Instant Noodles & Ramen | Nissin, Maruchan, Myojo, Acecook |
| `potato_snacks` | Potato & Corn Snacks | Calbee, Tohato |
| `chocolate` | Chocolate & Confectionery | Meiji, Lotte, Glico |
| `beverages` | RTD Beverages | Ito En, Kirin, Suntory, Coca-Cola |
| `instant_beverages` | Instant Coffee & Powder Drinks | AGF Blendy, Nescafe, UCC |
| `rice_crackers` | Rice Crackers & Senbei | Kameda, Iwatsuka, Bourbon |
| `packaged_meals` | Packaged / Retort Meals | House, S&B, Otsuka, Ajinomoto |
| `supplements` | Protein & Supplement Bars | Otsuka, Morinaga, DHC, Asahi |
| `soft_candy` | Soft Candy & Gummies | HI-CHEW, Kasugai, UHA, Nobel, Meiji |
| `soup` | Soup & Miso Soup | Marukome, Hanamaruki, Knorr, Pokka |

All values are per-100g, cross-verified against Open Food Facts barcodes and official Japanese brand nutrition pages.

---

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `GROQ_API_KEY` | Optional | Groq API key for LLM-powered improvement suggestions. Get free at [console.groq.com](https://console.groq.com). If not set, suggestions fall back to rule-based generation. |
| `PYTORCH_ALLOC_CONF` | Auto-set | Set to `expandable_segments:True` in `ocr.py` before CUDA initialises. Reduces fragmentation-related OOM errors during multi-pass inference. |

---

## Configuration

### Model loading (business/services/ocr.py)

The model loader tries three paths automatically:

```
Path 1 — 4-bit NF4 + Flash Attention 2   (A100 / H100)   ~6.5GB VRAM
Path 2 — 4-bit NF4, standard attention   (T4 / V100)     ~6.5GB VRAM
Path 3 — float16, no quantization        (any GPU)        ~14GB VRAM
```

No manual configuration needed — the best available path is selected at runtime.

### Changing DRI standards

Edit the lookup tables in `consumer/services/dri.py` — `VITAMIN_TABLE`, `MINERAL_TABLE`, `PA_MALE`, `PA_FEMALE`. All values sourced from USDA DRI 2002/2005 and National Academies reports.

### Updating diet blocklists

Edit `data/diet_blocklists.json`. Keys: `vegan_block`, `vegan_uncertain`, `vegetarian_block`, `vegetarian_uncertain`, `keto_block`, `keto_caution`, `keto_carb_limit_g`, `diabetic_block`, `diabetic_caution`, `diabetic_friendly_sweeteners`, `diabetic_carb_caution_g`, `diabetic_carb_block_g`.

### Updating the competitor product database

Edit `data/product_database.json`. Each product entry requires: `name`, `calories`, `protein`, `fat`, `carbohydrates`, `sodium`, `sugar`, `fiber` — all per-100g. Add `off_barcode` (Open Food Facts barcode) for traceability.

---

## Known Limitations

**Storage** — User accounts and scan records are stored in CSV files with `fcntl` file locking. This works for single-machine deployments with a small number of concurrent users. For production scale, migrate to a relational database (SQLite for single-server, PostgreSQL for multi-server).

**Password hashing** — SHA-256 is used for simplicity. Production deployments should replace with bcrypt or Argon2 (intentionally slow to resist brute-force attacks).

**`fcntl` module** — File locking uses the Unix `fcntl` module. Not available on Windows. For Windows deployment, replace with the `msvcrt` module or use a database.

**Business OCR latency** — The 7-step Qwen pipeline takes 30–90 seconds per scan depending on GPU. This is a single-user operation — concurrent business scans queue behind the cached model. For multiple concurrent business users, deploy Qwen as a separate microservice with a task queue (e.g. Celery + Redis + vLLM).

**Groq rate limits** — The free Groq tier has request rate limits. If limits are hit, `generate_suggestions()` falls back to rule-based suggestions automatically with no user-facing error.

**OCR accuracy** — OCR quality depends heavily on image quality. For best results: photograph in good lighting, hold the camera parallel to the label, ensure the nutrition facts table is fully visible and in focus.

---

## License

This project is for educational and research purposes.

---

## Acknowledgements

- [Qwen2.5-VL](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) — Alibaba Cloud
- [Open Food Facts](https://world.openfoodfacts.org) — competitor product nutrition data
- [Groq](https://groq.com) — fast LLM inference for suggestions
- USDA National Academies — Dietary Reference Intake tables
- Japan Consumer Affairs Agency — Food Labelling Standards (食品表示基準)