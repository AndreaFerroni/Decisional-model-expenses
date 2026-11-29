# Benchmarks — v1.0 Release Report

All measurements below were executed locally on CPU (`onnxruntime 1.23.2`) against the **10,000-row Dual-Regime Test Set** (`4,999` `seen_brand` + `5,001` `unseen_entity`, `8,000` IT + `2,000` EU), plus **61 curated IT/EU edge cases**. Raw JSON metrics are archived in [artifacts/benchmark_results.json](artifacts/benchmark_results.json) and [artifacts/training_histories.json](artifacts/training_histories.json).

---

## 1. Model Tournament & Ablation (`v0_beta` vs Colab T4 Candidates)

Each candidate was trained on Google Colab **Tesla T4** (FP16 AMP, 5 epochs, effective batch size 256, Prune-First 30k tokenizer before training) and quantized dynamically with `QUInt8_all`.

| Model | 10k Micro Top-1 | 10k Micro Top-3 | 10k Macro Top-1 | Macro-F1 (53) | Seen Brands | Unseen Entities | IT Top-1 | EU Top-1 | Edge Cases (61) | ONNX INT8 Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v0_beta`** *(Old MiniLM-L12)* | 75.01% | 84.60% | 78.62% | 75.26% | 74.37% | 75.64% | 79.15% | 58.45% | 47/61 (77.0%) | 32.09 MB |
| **`exp_a_minilm_ce`** *(MiniLM-L12 + CE)* | 88.27% | 91.42% | 89.70% | 88.34% | 99.02% | 77.52% | 91.57% | 75.05% | 59/61 (96.7%) | 32.10 MB |
| **`exp_b_minilm_cosface`** *(MiniLM-L12 + CosFace)* | 88.22% | 91.11% | 89.66% | 88.25% | **99.08%** | 77.36% | 91.65% | 74.50% | 59/61 (96.7%) | 32.10 MB |
| **`exp_c_e5_small` (Champion)** *(e5-small + CE)* | **89.39%** | **92.73%** | **91.18%** | **89.43%** | 98.82% | **79.96%** | **92.46%** | **77.10%** | **60/61 (98.4%)** | **32.10 MB** |

### Quantization Fidelity (`exp_c_e5_small`)
- **FP32 Test Micro Top-1**: `89.81%` (`91.65%` Macro Top-1)
- **INT8 (`QUInt8_all`) Test Micro Top-1**: `89.39%` (**`-0.42 pp`** delta across 10k rows, **32.10 MB** ONNX + **2.10 MB** tokenizer).

---

## 2. CPU Inference Latency (`exp_c_e5_small` ONNX INT8, Dynamic Padding)

| Workload | Mean Latency | p50 | p95 | Min | Throughput |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Single transaction (1 tx)** | 5.82 ms | 5.53 ms | 8.55 ms | 3.25 ms | ~172 tx/s |
| **Batch 32** | 141.43 ms | — | — | 113.51 ms | **226.3 tx/s** |
| **Batch 100** | 585.35 ms | — | — | 516.57 ms | 170.8 tx/s |
| **Batch 128** | 743.22 ms | — | — | 678.96 ms | 172.2 tx/s |
| **Dual-Scope Cosine (`53 × 384D`)** | **6.34 µs** | — | — | — | — |

---

## 3. Edge-Case Breakdown (`exp_c_e5_small`, 60/61 Micro, 61/61 Macro)

| Group | Micro Accuracy | Macro Accuracy |
| :--- | :---: | :---: |
| `BARE_FINTECH` | 13 / 13 (100.0%) | 13 / 13 (100.0%) |
| `POS_TRUNC` | 8 / 8 (100.0%) | 8 / 8 (100.0%) |
| `WRAPPER` (`PAYPAL *`, `STRIPE *`, `SUMUP *`) | 12 / 13 (92.3%) | 13 / 13 (100.0%) |
| `SEPA_SDD` | 9 / 9 (100.0%) | 9 / 9 (100.0%) |
| `HARD_NEG` | 13 / 13 (100.0%) | 13 / 13 (100.0%) |
| `INFLOW` | 5 / 5 (100.0%) | 5 / 5 (100.0%) |

---

## 4. Calibrated Dual-Scope Thresholds (`exp_c_e5_small`)

Stored in [artifacts/onnx_int8/taxonomy_embeddings.json](artifacts/onnx_int8/taxonomy_embeddings.json):

- **`auto_threshold = 0.35`**: **78.94%** `AUTO_ASSIGN` coverage at **99.01%** Micro precision (**99.30%** Macro precision).
- **`suggest_threshold = 0.45`**, **`suggest_margin = 0.05`**: **100.0%** Alert Precision (**0.0%** false-alert rate) with **47.98%** recall on hidden/disabled user categories.
