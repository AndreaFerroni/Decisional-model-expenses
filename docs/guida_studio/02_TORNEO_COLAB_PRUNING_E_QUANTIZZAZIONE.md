# 02 — Torneo su Colab Tesla T4: Prune-First, Loss e Quantizzazione INT8

Per scegliere la migliore combinazione tra backbone multilingua e funzione di perdita, abbiamo eseguito un **torneo controllato a 3 esperimenti** su Google Colab (**Tesla T4**, FP16 AMP, batch effettivo 256, 5 epoche, ~8.5 min ciascuno) usando [03_train_and_export.py](../../scripts/03_train_and_export.py).

![Curve di Training Torneo Colab](./assets/03_torneo_training_curves.png)

---

## 1. Strategia Prune-First (Vocabolario 30k prima del Training)

Nella `v0_beta`, il vocabulary pruning veniva applicato **dopo** il fine-tuning. Nella `v1.0` abbiamo invertito l'ordine (**Prune-First**):
1. Riduciamo il vocabolario del tokenizer a **30.000 token** mantenendo tutti i token speciali e i token ad alta frequenza sui testi bancari IT/EU (~2.10 MB su disco).
2. Eseguiamo il fine-tuning direttamente sul modello potato: in questo modo i layer Transformer si adattano fin dall'epoca 1 alla reale segmentazione sub-word disponibile a runtime.

---

## 2. I 3 Sfidanti e il Risultato del Benchmark (Test Set 10k + 61 Edge-Case)

![Confronto Ablation Modelli](./assets/04_confronto_modelli_ablation.png)

| Modello | 10k Micro Top-1 | Seen-Brand | Unseen-Entity | EU Locale | Macro-F1 (53) | Edge-Cases (61) | Dimensione ONNX INT8 | Latenza CPU (1 tx) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **v0 Beta** *(vecchio MiniLM)* | 75.01% | 74.37% | 75.64% | 58.45% | 75.26% | 47/61 (77.0%) | 32.09 MB | 5.54 ms |
| **Exp A** *(MiniLM-L12 + CE)* | 88.27% | 99.02% | 77.52% | 75.05% | 88.34% | 59/61 (96.7%) | 32.10 MB | 5.36 ms |
| **Exp B** *(MiniLM-L12 + CosFace)* | 88.22% | **99.08%** | 77.36% | 74.50% | 88.25% | 59/61 (96.7%) | 32.10 MB | 5.96 ms |
| **Exp C (Champion)** *(e5-small + CE)* | **89.39%** | 98.82% | **79.96%** | **77.10%** | **89.43%** | **60/61 (98.4%)** | **32.10 MB** | **5.82 ms** |

### Perché ha vinto `Exp C (intfloat/multilingual-e5-small + Cross-Entropy)`?
- **Generalizzazione superiore su entità mai viste (`79.96%` vs `77.52%`)**: `+2.44 pp` rispetto a MiniLM su `unseen_entity` e `+2.05 pp` su transazioni `EU`.
- **Edge-Cases quasi perfetti**: **60/61 Micro (98.4%)** e **61/61 Macro (100.0%)** — l'unico scarto micro è `PAYPAL *ZALANDO SE` predetto come `shopping_clothing_shoes` invece di `shopping_general_marketplace`.
- **Stesso footprint compatto**: `32.10 MB` ONNX INT8 (`QUInt8_all`) + `2.10 MB` tokenizer, con un calo da FP32 (`89.81%`) a INT8 (`89.39%`) di soli **-0.42 punti percentuali**.
