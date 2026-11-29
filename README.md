# Decisional Model Expenses — On-Device Bank Transaction Categorizer (v1.0)

[![CI](https://github.com/AndreaFerroni/Decisional-model-expenses/actions/workflows/ci.yml/badge.svg)](https://github.com/AndreaFerroni/Decisional-model-expenses/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![ONNX Runtime INT8](https://img.shields.io/badge/ONNX%20Runtime-INT8%20(32.1%20MB)-brightgreen.svg)](https://onnxruntime.ai/)
[![Zero PII](https://img.shields.io/badge/privacy-100%25%20on--device%20%7C%20zero%20PII-informational.svg)](tests/test_zero_pii.py)

> **[Italiano (`README.it.md`)](README.it.md)** · **[Benchmarks (`BENCHMARKS.md`)](BENCHMARKS.md)** · **[Taxonomy (`TAXONOMY.md`)](TAXONOMY.md)** · **[Visual Study Guide (`docs/guida_studio/`)](docs/guida_studio/00_PANORAMICA_E_ARCHITETTURA.md)**

A **100% on-device, zero-cloud** personal finance transaction categorizer built around a Prune-First **INT8 ONNX Bi-Encoder** (`intfloat/multilingual-e5-small`, **32.10 MB** + **1.24 MB** 30k tokenizer), **Dual-Scope Decision Engine** (`C_all` vs `C_user`), **Zero-LLM Missing Category Detector**, and **2-Level SQLite Continual Learning** (Exact Rule Cache + 384D k-NN Prototypes).

![System Architecture](docs/guida_studio/assets/01_architettura_sistema.png)

---

## Key Highlights (v1.0)

- **Compact & Fast on CPU**: **32.10 MB** `QUInt8_all` ONNX model (`5.82 ms` mean single-transaction latency on CPU, `~226 tx/s` at batch size 32, `6.34 µs` Dual-Scope cosine projection).
- **Strong Generalization Across IT & EU Banking**:
  - **89.39% Micro Top-1** / **91.18% Macro Top-1** / **89.43% Macro-F1** across **15 Macro × 53 Micro** categories on a 10,000-row Dual-Regime test set.
  - **98.82%** on Seen Brands (zero raw-text leakage) and **79.96%** on Unseen Entities (zero entity overlap).
  - **98.4% (60/61 Micro, 61/61 Macro)** on curated IT/EU banking edge cases (truncated POS, SEPA/SDD, PayPal/Stripe/SumUp wrappers, hard negatives, inflows).
- **Dual-Scope Intelligence (`C_all` vs `C_user`)**:
  - `AUTO_ASSIGN` (`auto_threshold=0.35`): **78.94%** coverage at **99.01%** Micro precision, with automatic Macro rollup in `minimalist` mode.
  - `SUGGEST_MISSING_CATEGORY` (`suggest_threshold=0.45`, `suggest_margin=0.05`): **100.0%** alert precision (**0%** false-alert rate) detecting disabled categories, with permanent Fold-in support.
  - `ASK_USER_HITL` & `CUSTOM_USER_CATEGORY`: human-in-the-loop corrections immediately persist to SQLite Level 0 (exact normalized `merchant_key`) and Level 1 (384D k-NN prototypes).
- **Web/Browser Ready (Phase 2)**: Standard `input_ids` / `attention_mask` ONNX graph + self-contained `tokenizer.json` and `taxonomy_embeddings.json` ready for `onnxruntime-web` (WASM/WebGPU) in GitHub Pages.

![Model Ablation Comparison](docs/guida_studio/assets/04_confronto_modelli_ablation.png)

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
expense-categorizer predict "PAGAMENTO POS ESSELUNGA MILANO" --amount 42.50 --direction OUT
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
├── .github/workflows/ci.yml        # Automated pytest + CLI verification on Python 3.10 & 3.12
├── .gitattributes                  # Linguist stats exclusion for generated artifacts
├── artifacts/
│   ├── onnx_int8/                  # Champion INT8 ONNX model, 30k tokenizer & taxonomy prototypes
│   ├── benchmark_results.json      # Full 10k + edge-case + latency summary metrics
│   └── training_histories.json     # 5-epoch Colab T4 training curves
├── data/
│   └── sample_statement.tsv        # 84-row synthetic zero-PII bank statement for CLI demos/tests
├── docs/guida_studio/              # Illustrated Italian study guide + 6 data-driven PNG charts
├── notebooks/train_colab.ipynb     # Clean Colab training & ONNX INT8 export notebook
├── scripts/
│   ├── 01_scrape_open_data.py      # Open-data merchant & entity collection (NSI, ISTAT, MIMIT)
│   ├── 02_generate_dataset.py      # 3-Tier & Dual-Regime synthetic generator (80k/10k/10k)
│   ├── 03_train_and_export.py      # Prune-First training & validation-driven INT8 export
│   └── 04_generate_study_charts.py # Reproducible matplotlib chart generator
├── src/expense_categorizer/        # Modular Python package (CLI, parsers, ONNX, SQLite, engine)
├── tests/                          # 24 unit, integration, CLI, and regex Zero-PII tests
├── BENCHMARKS.md                   # Detailed v1.0 benchmark report
├── TAXONOMY.md                     # 15 Macro x 53 Micro canonical taxonomy
├── DATASET_GENERATION.md           # Dataset engineering documentation
└── MODEL_TRAINING_COLAB.md         # Colab tournament & ONNX INT8 export guide
```
