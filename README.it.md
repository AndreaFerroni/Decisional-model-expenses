# Decisional Model Expenses — Classificatore Bancario On-Device (v1.0)

[![CI](https://github.com/AndreaFerroni/Decisional-model-expenses/actions/workflows/ci.yml/badge.svg)](https://github.com/AndreaFerroni/Decisional-model-expenses/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![ONNX Runtime INT8](https://img.shields.io/badge/ONNX%20Runtime-INT8%20(32.1%20MB)-brightgreen.svg)](https://onnxruntime.ai/)
[![Zero PII](https://img.shields.io/badge/privacy-100%25%20on--device%20%7C%20zero%20PII-informational.svg)](tests/test_zero_pii.py)

> **[English (`README.md`)](README.md)** · **[Benchmarks (`BENCHMARKS.md`)](BENCHMARKS.md)** · **[Tassonomia (`TAXONOMY.md`)](TAXONOMY.md)** · **[Guida Illustrata (`docs/guida_studio/`)](docs/guida_studio/00_PANORAMICA_E_ARCHITETTURA.md)**

Gli estratti conto bancari reali (Revolut, bonifici SEPA, addebiti SDD, stringhe POS troncate, wrapper PayPal/Stripe) contengono descrizioni rumorose difficili da catalogare a mano — e troppo sensibili per essere inviate ad API cloud o LLM esterni.

**Decisional Model Expenses** trasforma automaticamente i movimenti bancari in categorie di spesa strutturate su **15 Macro × 53 Micro-categorie** (es. *Supermercati*, *Luce & Gas*, *Farmacia*, *Carburante & EV*, *Stipendio & Rimborsi*) **100% offline su CPU** grazie a un modello **ONNX INT8 da 32.10 MB**. Filtra la liquidità interna (giroconti, top-up, salvadanai), si adatta alle categorie scelte dall'utente e impara dalle sue correzioni in un database SQLite locale.

---

## Cosa Fa (Esempi Reali)

| Riga dell'Estratto Conto | Importo | Decisione & Categoria | Perché Funziona |
| :--- | :---: | :--- | :--- |
| `CONAD SUPERSTORE BOLOGNA` | `-41,20 €` | `AUTO_ASSIGN` → `food_groceries` (`0.352`) | Catena nota + fascia d'importo |
| `PARAFARMACIA CONAD BOLOGNA` | `-14,50 €` | `AUTO_ASSIGN` → `health_pharmacy` (`0.463`) | Preserva il modificatore `PARAFARMACIA` |
| `CONAD SELF 24H CARBURANTI` | `-55,00 €` | `AUTO_ASSIGN` → `transport_fuel_ev` (`0.587`) | Preserva il modificatore `CARBURANTI` |
| `POS TABACCHERIA CENTRALE` | `-6,50 €` | `SUGGEST_MISSING` → `vices_tobacco` | Match certo fuori profilo utente: attivabile o fold-in |
| `BONIFICO / Esercente Locale Ignoto` | `-32,15 €` | `ASK_USER_HITL` → Salvato in locale | Chiede conferma 1 volta; poi hit SQLite Livello 0 / k-NN |

I tre pilastri architetturali:
1. **Bi-Encoder INT8 Offline (`multilingual-e5-small`)**: codifica `[IN|OUT | BUCKET_IMPORTO] descrizione` in un vettore L2 a 384 dimensioni su CPU (`5.82 ms` medi) e calcola la similarità con i 53 prototipi (`6.34 µs`).
2. **Motore Dual-Scope (`C_all` vs `C_user`)**: confronta tutte le 53 categorie globali separatamente dal profilo attivo dell'utente (`C_user`), abilitando il rollup *Minimalist* automatico e un **Detector Zero-LLM di Categorie Mancanti** (`100.0%` di alert precision, `0%` falsi allarmi).
3. **Continual Learning SQLite a 2 Livelli**: ogni correzione manuale aggiorna **Livello 0** (`merchant_key` normalizzata esatta) e **Livello 1** (prototipi 384D k-NN utente e custom) senza alcun retraining.

![Architettura del Sistema](docs/guida_studio/assets/01_architettura_sistema.png)

---

## Come Siamo Arrivati alla v1.0 (Il Percorso Ingegneristico)

Invece di fermarci a un prototipo grezzo, la `v1.0` è il risultato di quattro iterazioni misurate:

1. **Fase 1 — Diagnosi della Beta & Dataset Open-Data a 3 Tier (`100k` righe)**  
   L'audit su `v0_beta` (`75.01%` sul test v1.0) ha evidenziato tre limiti: diluizione uniforme dei grandi brand (`Lidl`, `Esselunga`), bias delle ragioni sociali MIMIT (`S.R.L.`/`S.P.A.`) verso i carburanti e assenza di template *bare fintech* (`PAYPAL *`, `STRIPE *`, `SATISPAY`, `SDD`). Abbiamo riscritto il generatore con **campionamento Zipfiano a 3 tier** (`65%` brand flagship IT/EU, `20%` catene OSM NSI, `15%` entità locali bilanciate) da Open Data pubblici (OSM NSI, ISTAT, MIMIT) e costruito un **Test Set Dual-Regime da 10.000 righe** (`4.999` Seen Brands senza collisioni di testo + `5.001` Unseen Entities senza sovrapposizione di entità, `80%` IT / `20%` EU).
2. **Fase 2 — Pruning Preventivo (Prune-First) & Torneo su Colab T4**  
   Anziché potare i token *dopo* il fine-tuning, abbiamo ridotto il vocabolario ai **30.000 token** bancari più utili (`1.24 MB`) **prima** del training FP16 su Google Colab Tesla T4 (5 epoche). Nel torneo controllato tra `MiniLM-L12 CE`, `MiniLM-L12 CosFace` e `multilingual-e5-small CE` sugli stessi 10k + 61 edge-case, **`intfloat/multilingual-e5-small` ha vinto**, portando gli *Unseen* a `79.96%`, l'EU a `77.10%` e gli edge-case da `47/61 (77.0%)` a **`60/61 (98.4%)` Micro (`61/61` Macro)**.
3. **Fase 3 — Quantizzazione INT8 Guidata dalla Validation**  
   Confrontati `QUInt8_all`, `QInt8_all` e `QInt8_matmul_gemm` in validazione, abbiamo scelto **`QUInt8_all`** (**32.10 MB**, `5.82 ms` / `226.3 tx/s` batch 32 su CPU) perdendo appena **`-0.42 pp`** rispetto a FP32 (`89.81%` → `89.39%`).
4. **Fase 4 — Calibrazione Soglie, Pacchetto Python & CI**  
   Calibrate le soglie sulla distribuzione reale del modello Champion (`auto_threshold=0.35` → `78.94%` copertura automatica con `99.01%` di precisione Micro; `suggest_threshold=0.45`, `suggest_margin=0.05` → `100.0%` alert precision, `0.0%` falsi allarmi), impacchettato il tutto con CLI, persistenza SQLite, test Zero-PII a regex, GitHub Actions CI (`Python 3.10` & `3.12`) e grafo pronto per la Fase 2 nel browser (`onnxruntime-web`).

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
