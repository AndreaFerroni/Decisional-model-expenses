# Decisional Model Expenses — Classificatore Bancario On-Device (v1.0)

[![CI](https://github.com/AndreaFerroni/Decisional-model-expenses/actions/workflows/ci.yml/badge.svg)](https://github.com/AndreaFerroni/Decisional-model-expenses/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![ONNX Runtime INT8](https://img.shields.io/badge/ONNX%20Runtime-INT8%20(32.1%20MB)-brightgreen.svg)](https://onnxruntime.ai/)
[![Zero PII](https://img.shields.io/badge/privacy-100%25%20on--device%20%7C%20zero%20PII-informational.svg)](tests/test_zero_pii.py)

> **[English (`README.md`)](README.md)** · **[Benchmarks (`BENCHMARKS.md`)](BENCHMARKS.md)** · **[Tassonomia (`TAXONOMY.md`)](TAXONOMY.md)** · **[Guida Illustrata (`docs/guida_studio/`)](docs/guida_studio/00_PANORAMICA_E_ARCHITETTURA.md)**

Classificatore di transazioni bancarie **100% on-device e zero-cloud**, basato su un **Bi-Encoder ONNX INT8** (`intfloat/multilingual-e5-small` con vocabolario potato a 30k token, **32.10 MB** + **1.24 MB** tokenizer), **Motore Decisionale Dual-Scope** (`C_all` vs `C_user`), **Detector Zero-LLM di Categorie Mancanti** e **Continual Learning locale SQLite a 2 livelli** (Cache esatta + prototipi k-NN 384D).

![Architettura del Sistema](docs/guida_studio/assets/01_architettura_sistema.png)

---

## Caratteristiche Principali (v1.0)

- **Compatto e Veloce su CPU**: **32.10 MB** (`QUInt8_all`), latenza media singola transazione **5.82 ms** su CPU, throughput **226.3 tx/s** (batch 32) e proiezione Dual-Scope in **6.34 µs**.
- **Generalizzazione Solida su Movimenti IT ed EU**:
  - **89.39% Micro Top-1** / **91.18% Macro Top-1** / **89.43% Macro-F1** su **15 Macro × 53 Micro-categorie** (test set Dual-Regime da 10.000 righe).
  - **98.82%** su *Seen Brands* (zero collisioni di testo) e **79.96%** su *Unseen Entities* (zero sovrapposizione di entità).
  - **98.4% (60/61 Micro, 61/61 Macro)** su edge-case bancari IT/EU (POS troncati, SEPA/SDD, wrapper PayPal/Stripe/SumUp, hard negatives, entrate).
- **Intelligenza Dual-Scope (`C_all` vs `C_user`)**:
  - `AUTO_ASSIGN` (`auto_threshold=0.35`): **78.94%** di copertura con **99.01%** di precisione Micro, e rollup automatico in modalità `minimalist`.
  - `SUGGEST_MISSING_CATEGORY` (`suggest_threshold=0.45`, `suggest_margin=0.05`): **100.0%** di alert precision (**0%** falsi allarmi) per proporre categorie disabilitate o applicare *Fold-in* permanente.
  - `ASK_USER_HITL` e `CUSTOM_USER_CATEGORY`: le correzioni utente aggiornano subito SQLite Livello 0 (chiave esercente normalizzata) e Livello 1 (prototipi 384D k-NN).
- **Pronto per WebAssembly / GitHub Pages (Fase 2)**: grafo ONNX standard (`input_ids`, `attention_mask`) compatibile con `onnxruntime-web`.

---

## Riepilogo Benchmark (Test Set 10k Dual-Regime + 61 Edge-Case)

| Modello | Micro Top-1 | Seen | Unseen | EU | Macro-F1 | Edge (61) | Dimensione | Latenza CPU (1 tx) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v0_beta`** *(vecchio MiniLM-L12)* | 75.01% | 74.37% | 75.64% | 58.45% | 75.26% | 47/61 (77.0%) | 32.09 MB | 5.54 ms |
| **`exp_a_minilm_ce`** *(MiniLM + CE)* | 88.27% | 99.02% | 77.52% | 75.05% | 88.34% | 59/61 (96.7%) | 32.10 MB | **5.36 ms** |
| **`exp_b_minilm_cosface`** | 88.22% | **99.08%** | 77.36% | 74.50% | 88.25% | 59/61 (96.7%) | 32.10 MB | 5.96 ms |
| **`exp_c_e5_small` (Champion)** | **89.39%** | 98.82% | **79.96%** | **77.10%** | **89.43%** | **60/61 (98.4%)** | **32.10 MB** | 5.82 ms |

![Confronto Ablation Modelli](docs/guida_studio/assets/04_confronto_modelli_ablation.png)

---

## Avvio Rapido

### 1. Installazione

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Utilizzo CLI

Predizione singola:
```bash
expense-categorizer predict "ESSELUNGA MILANO" --amount 42.50 --direction OUT
```

Esempio output JSON:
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

Classificazione di un estratto conto sintetico (Zero-PII):
```bash
expense-categorizer classify \
  --input data/sample_statement.tsv \
  --owner-name "Mario Rossi" \
  --mode analytical \
  --lang it
```

Confronto tra ONNX INT8 e baseline Mock:
```bash
expense-categorizer compare \
  --input data/sample_statement.tsv \
  --owner-name "Mario Rossi"
```

### 3. Test Suite

```bash
pytest -v tests/
```

---

## Riproduzione Dataset & Training

I registri Open Data generati (`merchants_registry.json`, `italian_locations.json`) e gli split `.jsonl` da 100k righe sono esclusi da Git tramite `.gitignore` per mantenere il repository snello. Puoi rigenerarli e riallenare il modello ONNX INT8 in locale o su Colab con:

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

## Documentazione e Approfondimenti

- [00 — Panoramica e Architettura del Sistema](docs/guida_studio/00_PANORAMICA_E_ARCHITETTURA.md)
- [01 — Audit Beta e Ingegneria del Dataset v1.0](docs/guida_studio/01_AUDIT_BETA_E_INGEGNERIA_DATASET.md)
- [02 — Torneo Colab, Prune-First e Quantizzazione INT8](docs/guida_studio/02_TORNEO_COLAB_PRUNING_E_QUANTIZZAZIONE.md)
- [03 — Dual-Scope, Calibrazione Soglie e Continual Learning](docs/guida_studio/03_DUAL_SCOPE_SOGLIE_E_CONTINUAL_LEARNING.md)
