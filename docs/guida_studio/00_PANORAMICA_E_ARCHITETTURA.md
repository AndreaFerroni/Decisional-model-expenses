# 00 — Panoramica e Architettura del Sistema (v1.0)

Questa guida spiega in modo chiaro e visuale come funziona il **Decisional Model Expenses v1.0**: un classificatore bancario **100% on-device**, progettato per girare su CPU (desktop, mobile o browser tramite WebAssembly/ONNX) senza inviare mai dati finanziari verso server cloud o API LLM esterne.

![Architettura del Sistema](./assets/01_architettura_sistema.png)

---

## 1. Il Problema da Risolvere

I movimenti bancari reali (es. estratti conto Revolut, bonifici SEPA, addebiti SDD, transazioni POS troncate e wrapper PayPal/Stripe) presentano quattro difficoltà principali:
1. **Testi sporchi e troncati**: stringhe maiuscole con codici carta (`*1234`), prefissi POS, codici provincia (`MI`, `BO`) o identificativi transazione.
2. **Ambiguità contestuale**: la stessa somma o lo stesso prefisso (`ADDEBITO SDD`, `PAYPAL *...`) cambia significato in base alla direzione (`IN` vs `OUT`) e alla fascia di importo.
3. **Personalizzazione senza retraining**: ogni utente usa un proprio sottoinsieme di categorie (`C_user`) rispetto alla tassonomia globale (`C_all` = 15 Macro × 53 Micro), e può introdurre categorie personali o correzioni.
4. **Privacy e latenza**: i dati bancari non devono lasciare il dispositivo e la classificazione deve avvenire in pochi millisecondi su CPU.

---

## 2. La Pipeline a 6 Stadi

1. **Input & Normalizzazione (`[DIR | BUCKET]`)**  
   Ogni transazione viene formattata in `[IN|OUT | MICRO|SMALL|MED|LARGE|XL] <descrizione>` e affiancata da una `merchant_key` normalizzata che rimuove rumore (codici carta, date, sigle provincia finali, prefissi `PAGAMENTO POS`, `PAYPAL *`) **preservando i modificatori semantici** (`ZARA` vs `ZARA HOME`, `CONAD` vs `PARAFARMACIA CONAD` vs `CONAD SELF 24H`).
2. **Filtro Liquidità Interna**  
   Giroconti verso sé stessi, ricariche carta (`Top-up`), salvadanai (`Vaults`/`Pocket`) e movimenti non completati (`REVERTED`/`FAILED`) vengono intercettati prima del modello per evitare di falsare spese ed entrate reali.
3. **Memoria Livello 0 (`SQLite Exact Cache`)**  
   Se la `merchant_key` normalizzata è già stata confermata o corretta dall'utente in passato, viene restituita in `< 0.05 ms` con confidenza `1.0`.
4. **Bi-Encoder ONNX INT8 (`multilingual-e5-small` Pruned 30k)**  
   Un Transformer multilingua quantizzato dinamicamente (`QUInt8_all`, **32.10 MB** + tokenizer **2.10 MB**) calcola un embedding L2-normalizzato a **384 dimensioni** in **5.82 ms** medi su CPU (`~226 tx/s` in batch da 32).
5. **Memoria Livello 1 (`k-NN 384D` su SQLite)**  
   Il vettore 384D viene confrontato con eventuali **categorie custom** dell'utente (`custom_proto_threshold = 0.45`) e con i **prototipi utente** appresi via feedback (`user_proto_threshold = 0.68`).
6. **Motore Decisionale Dual-Scope (`C_all` vs `C_user`)**  
   Il vettore viene proiettato sulla matrice dei 53 prototipi globali (`53 × 384`, prodotto scalare in **6.34 µs**) generando uno dei 4 stati finali: `AUTO_ASSIGN`, `SUGGEST_MISSING_CATEGORY`, `ASK_USER_HITL` o `CUSTOM_USER_CATEGORY`.

---

## 3. Struttura del Pacchetto Software (`src/expense_categorizer/`)

- `taxonomy.py`: definizione canonica delle 15 Macro × 53 Micro-categorie e helper bilingue (`IT` / `EN`).
- `preprocessing.py`: bucketing importi, formattazione `[DIR | BUCKET]`, `normalize_merchant_key` e filtro liquidità interna.
- `encoders.py`: `ONNXBiEncoder` con dynamic batch padding e `MockBiEncoder` deterministico per test unitari.
- `memory.py`: persistenza reale su `sqlite3` (regole esatte, fold-in permanenti, prototipi 384D utente e custom).
- `engine.py`: `OnDeviceDualScopeCategorizer` con caricamento automatico delle soglie calibrate da `taxonomy_embeddings.json`.
- `parsers.py` & `cli.py`: parser Revolut/CSV europei e CLI `expense-categorizer` (`predict`, `classify`, `compare`).
