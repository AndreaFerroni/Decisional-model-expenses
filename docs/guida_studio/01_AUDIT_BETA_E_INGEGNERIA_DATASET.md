# 01 — Audit della Beta e Ingegneria del Dataset v1.0

Prima di riallenare il modello, abbiamo eseguito un audit quantitativo rigoroso sulla versione `v0_beta` e isolato le cause strutturali degli errori.

![Diagnosi Dataset v1.0](./assets/02_diagnosi_dataset_tiers.png)

---

## 1. Perché la `v0_beta` aveva dei limiti (75.01% sul Test Set v1.0)

L'audit iniziale sul modello `v0_beta` (MiniLM-L12 quantizzato) ha evidenziato tre colli di bottiglia precisi nel vecchio generatore di dataset:

1. **Diluizione uniforme dei brand reali**  
   Nel vecchio dataset, marchi ad altissima frequenza reale (`Lidl`, `Esselunga`, `Leroy Merlin`, `Netflix`, `Amazon`) avevano peso simile a migliaia di micro-imprese o distributori locali MIMIT (`Gestori`), portando il modello a sovra-associare suffissi generici (`S.R.L.`, `S.P.A.`) alla categoria `transport_fuel_ev`.
2. **Assenza di template "bare fintech"**  
   Mancavano formati realistici senza prefisso POS classico (es. `PAYPAL *SPOTIFY`, `STRIPE *CURSOR AI`, `SUMUP *BAR CENTRALE`, `REVOLUT *...`).
3. **Valutazione non separata tra brand noti ed entità mai viste**  
   Senza distinguere *Seen Brands* da *Unseen Entities*, era impossibile misurare la vera capacità di generalizzazione su esercenti nuovi.

---

## 2. Come è stato progettato il Dataset v1.0 (`100.000` righe)

Lo script [02_generate_dataset.py](../../scripts/02_generate_dataset.py) genera **80.000** righe di train, **10.000** di validation e **10.000** di test secondo tre principi:

- **Campionamento a 3 Tier**:
  - **65% Tier-1 (Flagship Brands)**: catene e servizi ad alta frequenza IT/EU (`Esselunga`, `Conad`, `Lidl`, `Carrefour`, `Enel`, `Trenitalia`, `PayPal`, `Amazon`, `Spotify`, ecc.).
  - **20% Tier-2 (NSI / Secondari)**: esercenti locali, varianti regionali e servizi specialistici.
  - **15% Tier-3 (Ragioni Sociali & MIMIT bilanciati)**: imprese italiane generiche con controllo rigoroso per evitare bias verso il carburante.
- **25% Template Bare Fintech & Wrapper**: prefissi `PAYPAL *`, `STRIPE *`, `SUMUP *`, `SATISPAY`, addebiti `SEPA SDD` e stringhe POS troncate.
- **Dual-Regime Split nel Test Set (10.000 righe)**:
  - **4.999 `seen_brand`**: stessi brand del train ma con **zero collisioni di `raw_text`** (nuove città, importi, wrapper e troncamenti).
  - **5.001 `unseen_entity`**: **zero sovrapposizione di entità** col train — misura la generalizzazione pura su negozi/aziende mai visti.
  - **80% IT / 20% EU**: `8.000` righe italiane e `2.000` righe europee (`DE`, `FR`, `ES`, `AT`, `UK`).
