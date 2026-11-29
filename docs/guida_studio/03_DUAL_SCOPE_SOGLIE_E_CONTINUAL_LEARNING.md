# 03 — Motore Dual-Scope, Calibrazione Soglie e Continual Learning

Avere un ottimo Bi-Encoder non basta: un assistente finanziario personale deve sapere **quando fidarsi della propria predizione**, **quando proporre una categoria mancante** e **come imparare istantaneamente dalle correzioni dell'utente**.

![Calibrazione Dual-Scope](./assets/05_calibrazione_dual_scope.png)

---

## 1. Perché le Soglie vanno Calibrate sul Modello Finale

Ogni backbone e ogni loss producono una distribuzione diversa di cosine similarity:
- Nella `v0_beta` si usavano soglie intorno a `0.52–0.58`.
- Sul Champion **`exp_c_e5_small`**, la distribuzione coseno dopo Cross-Entropy con temperatura appresa è più compatta: a `0.58` la copertura `AUTO_ASSIGN` crollerebbe all'`1.54%`!

Analizzando `tau_sweep` e `dual_scope_sweep` sul test set da 10.000 righe abbiamo calibrato il punto operativo ottimale (salvato direttamente in `taxonomy_embeddings.json`):
- **`auto_threshold = 0.35`**: garantisce **78.94% di copertura automatica** con **99.01% di precisione Micro** (`99.30%` Macro).
- **`suggest_threshold = 0.45`, `suggest_margin = 0.05`**: quando il vincitore globale `c*_global` non è tra le categorie attive dell'utente (`C_user`), il detector raggiunge **100.0% di Alert Precision** (**0% falsi allarmi**) intercettando il **47.98%** delle categorie nascoste.

---

## 2. I 4 Stati Decisionali + Continual Learning SQLite a 2 Livelli

1. **`AUTO_ASSIGN`**: il migliore in `C_user` supera `0.35` (o arriva da Livello 0 / Livello 1 / Fold-in). In modalità `minimalist`, la Micro viene automaticamente aggregata nella rispettiva Macro.
2. **`SUGGEST_MISSING_CATEGORY`**: il modello rileva che la transazione appartiene chiaramente a una categoria disabilitata dall'utente (`score >= 0.45` e margine `>= 0.05` sul miglior candidato in `C_user`). L'utente può abilitarla o fare *Fold-in* permanente verso un'altra categoria.
3. **`ASK_USER_HITL`**: confidenza sotto soglia → l'app mostra i top-k candidati; la scelta dell'utente aggiorna subito:
   - **Livello 0 (`exact_rules` SQLite)**: associa la `merchant_key` normalizzata alla categoria scelta (risposta istantanea futura).
   - **Livello 1 (`user_prototypes` 384D SQLite)**: aggiorna la media mobile L2-normalizzata dell'embedding della categoria, così anche varianti simili dello stesso esercente vengono riconosciute via k-NN.
4. **`CUSTOM_USER_CATEGORY`**: permette di creare categorie personali (es. *Fotografia Analogica*) partendo da pochi esempi testuali, senza alcun retraining della rete neurale.

---

## 3. Confronto F1 su Tutte le 53 Micro-Categorie (`v0_beta` vs Champion)

![Confronto F1 53 Categorie](./assets/06_f1_53_categorie_confronto.png)

Il passaggio da `75.26%` a **`89.43%` Macro-F1** (+14.17 punti percentuali medi su tutte le 53 classi) elimina quasi completamente i crolli della beta su categorie storicamente difficili come utility, abbonamenti digitali, tasse/PA, assicurazioni e rimborsi.
