# Dataset Generation (v1.0)

The synthetic banking dataset (`100,000` rows: `80,000` train / `10,000` val / `10,000` test) is generated deterministically by [scripts/02_generate_dataset.py](scripts/02_generate_dataset.py) over the canonical **15 Macro × 53 Micro** taxonomy defined in [src/expense_categorizer/taxonomy.py](src/expense_categorizer/taxonomy.py).

## Key Design Principles

1. **3-Tier Merchant Sampling**:
   - **65% Tier-1 (Flagship Brands)**: High-frequency real IT & EU merchants (`Esselunga`, `Conad`, `Lidl`, `Enel`, `Trenitalia`, `Amazon`, `Spotify`, etc.).
   - **20% Tier-2 (NSI / Secondary)**: Regional chains and specialized services.
   - **15% Tier-3 (Balanced Ragioni Sociali & MIMIT)**: Generic corporate names and fuel stations balanced across categories to prevent `S.R.L.`/`S.P.A.` bias toward `transport_fuel_ev`.
2. **Realistic Banking Noise & Bare Fintech Templates (25%)**:
   - Truncated POS strings, card suffixes (`*1234`), city/province codes, `SEPA`/`SDD` direct debits, and payment wrappers (`PAYPAL *`, `STRIPE *`, `SUMUP *`, `SATISPAY`).
3. **Dual-Regime Evaluation Split (`test_dataset.jsonl`)**:
   - **4,999 `seen_brand` rows**: Known flagship brands with **zero `raw_text` collisions** against train.
   - **5,001 `unseen_entity` rows**: **Zero entity overlap** against train to measure pure out-of-distribution generalization.
   - **80% IT / 20% EU** locale split (`8,000` Italian, `2,000` EU across `DE`, `FR`, `ES`, `AT`, `UK`).
4. **Input Format**:
   - `[IN|OUT | MICRO|SMALL|MED|LARGE|XL] <normalized/noisy description>`

## Regenerate Locally

```bash
python scripts/02_generate_dataset.py
```
