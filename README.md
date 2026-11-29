# Decisional Model Expenses — On-Device Bank Transaction Categorizer (v1.0)

[![CI](https://github.com/AndreaFerroni/Decisional-model-expenses/actions/workflows/ci.yml/badge.svg)](https://github.com/AndreaFerroni/Decisional-model-expenses/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![ONNX Runtime INT8](https://img.shields.io/badge/ONNX%20Runtime-INT8%20(32.1%20MB)-brightgreen.svg)](https://onnxruntime.ai/)
[![Zero PII](https://img.shields.io/badge/privacy-100%25%20on--device%20%7C%20zero%20PII-informational.svg)](tests/test_zero_pii.py)

> **[Italiano (`README.it.md`)](README.it.md)** · **[Benchmarks (`BENCHMARKS.md`)](BENCHMARKS.md)** · **[Taxonomy (`TAXONOMY.md`)](TAXONOMY.md)** · **[Visual Study Guide (`docs/guida_studio/`)](docs/guida_studio/00_PANORAMICA_E_ARCHITETTURA.md)**

Raw bank statement exports (Revolut, SEPA transfers, direct debits, truncated POS receipts, PayPal/Stripe wrappers) are noisy uppercase strings that are tedious to sort manually—and too sensitive to send to third-party cloud APIs or external LLMs.

**Decisional Model Expenses** automatically turns raw bank transactions into structured personal finance categories across **15 Macro × 53 Micro categories** (such as *Groceries*, *Energy & Gas*, *Pharmacy*, *Fuel & EV*, *Salary & Refunds*) **100% offline on CPU** in a **32.10 MB INT8 ONNX model**. It filters out internal transfers (self-transfers, card top-ups, vaults), adapts to the subset of categories each user actually enables, and learns immediately from user corrections in a local SQLite database.

---

## What It Does (Real Examples)

| Raw Bank Statement Line | Amount | Decision & Category | Why It Works |
| :--- | :---: | :--- | :--- |
| `CONAD SUPERSTORE BOLOGNA` | `-41.20 €` | `AUTO_ASSIGN` → `food_groceries` (`0.352`) | Known retail brand + amount bucket |
| `PARAFARMACIA CONAD BOLOGNA` | `-14.50 €` | `AUTO_ASSIGN` → `health_pharmacy` (`0.463`) | Semantic modifier `PARAFARMACIA` preserved |
| `CONAD SELF 24H CARBURANTI` | `-55.00 €` | `AUTO_ASSIGN` → `transport_fuel_ev` (`0.587`) | Semantic modifier `CARBURANTI` preserved |
| `POS TABACCHERIA CENTRALE` | `-6.50 €` | `SUGGEST_MISSING` → `vices_tobacco` | Strong match outside active user profile; user can enable or fold-in |
| `BONIFICO / Unknown Local Merchant` | `-32.15 €` | `ASK_USER_HITL` → Saved locally | Asks user once; future runs hit SQLite Level 0 / Level 1 k-NN |

How the three pieces fit together:
1. **Offline INT8 Bi-Encoder (`multilingual-e5-small`)**: Encodes `[IN|OUT | AMOUNT_BUCKET] description` into a 384D unit vector on CPU (`5.82 ms` mean) and scores it against the 53 category prototypes (`6.34 µs`).
2. **Dual-Scope Decision Engine (`C_all` vs `C_user`)**: Scores all 53 global categories separately from the user's active profile (`C_user`), enabling automatic *Minimalist* macro rollups and a zero-LLM **Missing Category Detector** (`100.0%` alert precision, `0%` false alerts).
3. **2-Level Local Continual Learning (SQLite)**: Every manual confirmation updates both **Level 0** (exact normalized `merchant_key` lookup) and **Level 1** (384D user & custom k-NN prototypes) with zero retraining.

![System Architecture](docs/assets/architecture_en.png)

---

## The Road to v1.0 (Engineering Journey)

Instead of shipping a raw prototype, `v1.0` was built through four iterative audit, dataset-engineering, and tournament stages:

1. **Stage 1 — Diagnosing Beta Failures & 3-Tier Open-Data Dataset (`100k` rows)**  
   Auditing `v0_beta` (`75.01%` on the v1.0 test suite) revealed three root causes: uniform dilution of high-frequency chains (like `Lidl` or `Esselunga`), `MIMIT` fuel-station corporate suffixes (`S.R.L.` / `S.P.A.`) biasing generic companies toward fuel, and missing bare fintech templates (`PAYPAL *`, `STRIPE *`, `SATISPAY`, `SDD`). We rebuilt the synthetic generator with **3-tier Zipfian sampling** (`65%` flagship IT/EU brands, `20%` OSM NSI chains, `15%` balanced local entities) from public open data (OSM NSI, ISTAT, MIMIT) and introduced a strict **Dual-Regime 10k test set** (`4,999` Seen Brands with zero raw-text collisions + `5,001` Unseen Entities with zero entity overlap, `80%` IT / `20%` EU).
2. **Stage 2 — Prune-First Vocabulary Compression & Colab T4 Tournament**  
   Rather than pruning tokens *after* fine-tuning, we pruned the multilingual vocabulary to the top **30,000 banking tokens** (`1.24 MB`) **before** 5-epoch FP16 training on Google Colab Tesla T4, letting Transformer weights adapt directly to the runtime tokenization. We benchmarked three candidates (`MiniLM-L12 CE`, `MiniLM-L12 CosFace`, `multilingual-e5-small CE`) on the identical 10k + 61 edge-case suite: **`intfloat/multilingual-e5-small` won**, boosting Unseen-Entity accuracy to `79.96%`, EU accuracy to `77.10%`, and banking edge cases from `47/61 (77.0%)` to **`60/61 (98.4%)` Micro (`61/61` Macro)**.
3. **Stage 3 — Validation-Driven INT8 Quantization**  
   Evaluated `QUInt8_all`, `QInt8_all`, and `QInt8_matmul_gemm` on the validation set and promoted **`QUInt8_all`** (**32.10 MB**, `5.82 ms` single tx / `226.3 tx/s` batch 32 on CPU), losing only **`-0.42 pp`** vs FP32 (`89.81%` → `89.39%`).
4. **Stage 4 — Threshold Calibration, Packaging & CI**  
   Swept cosine distributions on the champion model to set calibrated Dual-Scope defaults (`auto_threshold=0.35` → `78.94%` auto coverage at `99.01%` Micro precision; `suggest_threshold=0.45`, `suggest_margin=0.05` → `100.0%` alert precision, `0.0%` false-alert rate), packaged the engine with a clean CLI, SQLite persistence, regex Zero-PII tests, GitHub Actions CI (`Python 3.10` & `3.12`), and a graph ready for Phase 2 browser execution (`onnxruntime-web`).

---

## Benchmark Summary (10k Dual-Regime Test + 61 Edge-Cases)

| Model | Micro Top-1 | Seen | Unseen | EU | Macro-F1 | Edge (61) | Size | CPU Latency (1 tx) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v0_beta`** *(Old MiniLM-L12)* | 75.01% | 74.37% | 75.64% | 58.45% | 75.26% | 47/61 (77.0%) | 32.09 MB | 5.54 ms |
| **`exp_a_minilm_ce`** *(MiniLM + CE)* | 88.27% | 99.02% | 77.52% | 75.05% | 88.34% | 59/61 (96.7%) | 32.10 MB | **5.36 ms** |
| **`exp_b_minilm_cosface`** | 88.22% | **99.08%** | 77.36% | 74.50% | 88.25% | 59/61 (96.7%) | 32.10 MB | 5.96 ms |
| **`exp_c_e5_small` (Champion)** | **89.39%** | 98.82% | **79.96%** | **77.10%** | **89.43%** | **60/61 (98.4%)** | **32.10 MB** | 5.82 ms |

![Model Ablation Comparison](docs/assets/ablation_en.png)

---

## Quickstart

### 1. Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. CLI Usage

Predict a single transaction:
```bash
expense-categorizer predict "ESSELUNGA MILANO" --amount 42.50 --direction OUT
```

Sample JSON output:
```json
{
  "input": "[OUT | MED] ESSELUNGA MILANO",
  "status": "AUTO_ASSIGN",
  "assigned_category": "food_groceries",
  "macro_category": "food_dining",
  "confidence": 0.3575,
  "margin": 0.127,
  "source": "BIENCODER_DUAL_SCOPE"
}
```

Classify a full bank statement (synthetic zero-PII Revolut-style TSV included):
```bash
expense-categorizer classify \
  --input data/sample_statement.tsv \
  --owner-name "Mario Rossi" \
  --mode analytical \
  --lang en
```

Compare trained ONNX INT8 vs deterministic Mock baseline:
```bash
expense-categorizer compare \
  --input data/sample_statement.tsv \
  --owner-name "Mario Rossi"
```

### 3. Python API

```python
from expense_categorizer import OnDeviceDualScopeCategorizer

cat = OnDeviceDualScopeCategorizer.from_onnx_dir(
    "artifacts/onnx_int8",
    user_mode="analytical",
    lang="en",
    db_path="local_memory.sqlite",
)
res = cat.categorize("ADDEBITO SDD ENEL ENERGIA LUCE", amount=112.00, direction="OUT")
print(res.status, res.assigned_category, round(res.confidence, 3))
cat.close()
```

### 4. Run Tests

```bash
pytest -v tests/
```

---

## Reproduce Data & Training

Generated open-data registries (`merchants_registry.json`, `italian_locations.json`) and large `.jsonl` dataset splits are intentionally gitignored to keep the repository lightweight. You can regenerate the full 100k dataset and retrain the ONNX INT8 model at any time:

```bash
python scripts/01_scrape_open_data.py
python scripts/02_generate_dataset.py
python scripts/03_train_and_export.py \
  --exp-name exp_c_e5_small \
  --model-name intfloat/multilingual-e5-small \
  --loss-type ce \
  --epochs 5 \
  --batch-size 256 \
  --lr 3e-5 \
  --prune-vocab 30000
```

---

## Repository Structure

```text
Decisional-model-expenses/
├── .github/workflows/ci.yml      # GitHub Actions CI (Python 3.10 & 3.12)
├── .gitattributes                # Exclude generated JSON artifacts from stats
├── artifacts/
│   ├── onnx_int8/                # Champion ONNX INT8 model, 30k tokenizer & protos
│   ├── benchmark_results.json    # 10k test, edge-case, sweep & latency metrics
│   └── training_histories.json   # 5-epoch Colab T4 training curves
├── data/
│   └── sample_statement.tsv      # 84-row synthetic zero-PII bank statement
├── docs/
│   ├── assets/                   # English README architecture & ablation PNGs
│   └── guida_studio/             # Illustrated Italian study guide + 6 PNGs
├── notebooks/train_colab.ipynb   # Colab GPU training & INT8 export notebook
├── scripts/
│   ├── 01_scrape_open_data.py    # Open-data collector (NSI, ISTAT, MIMIT)
│   ├── 02_generate_dataset.py    # 3-Tier & Dual-Regime dataset generator
│   ├── 03_train_and_export.py    # Prune-First training & INT8 ONNX export
│   └── 04_generate_study_charts.py # Matplotlib chart generator (IT & EN)
├── src/expense_categorizer/      # Core package (CLI, parsers, ONNX, SQLite)
├── tests/                        # 24 unit, ONNX parity, CLI & Zero-PII tests
├── BENCHMARKS.md                 # Detailed v1.0 benchmark report
├── TAXONOMY.md                   # 15 Macro x 53 Micro canonical taxonomy
├── DATASET_GENERATION.md         # Dataset engineering documentation
└── MODEL_TRAINING_COLAB.md       # Colab tournament & ONNX INT8 export guide
```
