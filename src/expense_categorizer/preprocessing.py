"""Transaction input normalization, `[DIR | BUCKET]` formatting, and internal liquidity filter."""

from __future__ import annotations

import math
import re
import unicodedata
from typing import Optional

_BANK_PREFIX_RE = re.compile(
    r"^(?:"
    r"pagamento\s+pos\s+carta\s*\*?\d*\s*(?:del\s+\d{2}/\d{2}/\d{2,4}\s*)?(?:ore\s+\d{2}:\d{2}\s*)?(?:presso\s+)?|"
    r"pagamento\s+carta\s+n\.?\s*\*+\d+\s*|"
    r"pagamento\s+ricorrente\s+carta\s+|"
    r"card\s+payment\s*\*?\d*\s*|"
    r"addebito\s+diretto\s+sdd\s+a\s+favore\s+di\s+|"
    r"sdd\s+(?:core|sepa)\s+|"
    r"sepa\s+direct\s+debit\s+|"
    r"disposizione\s+bonifico\s+sepa\s+a\s+|"
    r"bonifico\s+(?:intesa\s+sanpaolo\s+a|sepa\s+(?:da|a)|disposto\s+a\s+favore\s+di)\s+|"
    r"accredito\s+(?:bonifico\s+(?:da)?|sepa\s+da|storno\s+carta\s*\*+\d+|storno|reso\s+merce)\s+|"
    r"rimborso\s+|storno\s+(?:pagamento\s+pos\s+)?|"
    r"aut\.?\s*\d{4,8}\s*eserc\.?\s*|"
    r"pagopa\s+|"
    r"google\s+pay\s*\*?\s*|apple\s+pay\s*\*?\s*|satispay\s*\*?\s*|"
    r"paypal\s*\*?\s*|stripe\s*\*?\s*|sumup\s*\*?\s*|sq\s*\*?\s*|"
    r"klarna\s*\*?\s*|amex\s*\*?\s*|revolut\s*\*?\d*\s*|bbva\s+carta\s*\*?\d*\s*|"
    r"n26\s+|"
    r"pos\s+"
    r")+",
    re.IGNORECASE,
)

_TRAILING_NOISE_RE = re.compile(
    r"\b(?:"
    r"iuv\s+\d+|mandato\s+\S+|cod\.?\s*mand\.?\s*\S+|ord\.?\s*[a-z0-9]+|"
    r"rif\.?\s*[a-z0-9/]+|p\.?\s*iva\s*\d+|term\.?\s*\d+|fattura\s+\d+/\d+|"
    r"s\.?p\.?a\.?|s\.?r\.?l\.?s?\.?|s\.?n\.?c\.?|s\.?a\.?s\.?|gmbh|ltd|inc|uab|sarl|bv"
    r")\b.*$",
    re.IGNORECASE,
)

_INPUT_TAG_RE = re.compile(r"^\[(?:IN|OUT)(?:\s*\|\s*[A-Z]+)?\]\s*", re.IGNORECASE)


def amount_to_bucket(amount: float) -> str:
    """Convert numeric transaction amount (EUR) into canonical logarithmic bucket."""
    val = abs(float(amount))
    if val < 5.0:
        return "MICRO"
    if val < 25.0:
        return "SMALL"
    if val < 120.0:
        return "MED"
    if val < 500.0:
        return "LARGE"
    return "XL"


def format_transaction_input(
    raw_text: str,
    amount: Optional[float] = None,
    direction: Optional[str] = None,
) -> str:
    """Format raw transaction string into canonical `[DIR | BUCKET] <RAW>` or `[DIR] <RAW>`."""
    clean_text = re.sub(r"\s+", " ", str(raw_text or "")).strip()
    if direction is not None:
        dir_tag = direction.strip().upper()
        if dir_tag not in ("IN", "OUT"):
            raise ValueError(f"Invalid direction: {direction!r} (expected 'IN' or 'OUT')")
    else:
        if amount is not None and not math.isnan(float(amount)) and float(amount) > 0:
            dir_tag = "IN"
        else:
            dir_tag = "OUT"

    if amount is None or (isinstance(amount, float) and math.isnan(amount)):
        return f"[{dir_tag}] {clean_text}"

    bucket = amount_to_bucket(float(amount))
    return f"[{dir_tag} | {bucket}] {clean_text}"


def normalize_merchant_key(raw_text: str) -> str:
    """Extract deterministic merchant lookup key for Level 0 SQLite cache.

    Strips bank/card prefixes, legal suffixes, terminal IDs, and trailing 2-letter
    province/country codes while preserving semantic modifiers (e.g., `zara` vs
    `zara home`, `conad` vs `parafarmacia conad` vs `conad self`).
    """
    txt = _INPUT_TAG_RE.sub("", str(raw_text or "")).strip()
    txt = unicodedata.normalize("NFKD", txt)
    txt = "".join(ch for ch in txt if not unicodedata.combining(ch))
    txt = txt.lower()
    txt = _BANK_PREFIX_RE.sub("", txt).strip()
    txt = _TRAILING_NOISE_RE.sub("", txt).strip()
    txt = re.sub(r"\*[a-z0-9]{4,}", " ", txt)
    txt = re.sub(r"\b\d{4,}\b", " ", txt)
    txt = re.sub(r"[^a-z0-9./]+", " ", txt)
    tokens = txt.split()
    if len(tokens) >= 2 and len(tokens[-1]) == 2 and tokens[-1].isalpha():
        tokens = tokens[:-1]
    return " ".join(tokens).strip()


def detect_internal_liquidity(
    desc: str,
    tipo: str = "",
    prodotto: str = "",
    owner_name: str = "",
) -> Optional[str]:
    """Identify internal liquidity, savings, ATM withdrawals, and self-transfers to exclude from budget."""
    prod_low = prodotto.strip().lower()
    tipo_low = tipo.strip().lower()
    desc_low = re.sub(r"\s+", " ", desc.strip().lower())

    if prod_low in ("risparmi", "savings", "pocket", "pockets", "vault", "vaults"):
        return "FILTERED_SAVINGS"

    if any(
        kw in desc_low
        for kw in (
            "fondi monetari flessibili",
            "fondo emergenza",
            "da pocket",
            "su pocket",
            "prelievo da pocket",
            "flexible cash funds",
            "to pocket",
            "from pocket",
            "to vault",
            "from vault",
        )
    ):
        return "FILTERED_POCKET_OR_MMF"

    if tipo_low in ("prelievo", "atm", "cash withdrawal") or any(
        kw in desc_low for kw in ("prelievo di contanti", "prelievo atm", "prelievo bancomat", "atm withdrawal")
    ):
        return "FILTERED_ATM_WITHDRAWAL"

    if tipo_low in ("ricarica", "top-up", "topup") and not any(
        kw in desc_low for kw in ("pagamento da", "payment from", "rimborso", "refund", "stipendio", "salary")
    ):
        return "FILTERED_SELF_TOPUP"

    if any(
        kw in desc_low
        for kw in (
            "giroconto interno",
            "giroconto tra conti",
            "trasferimento tra conti propri",
            "internal transfer",
        )
    ):
        return "FILTERED_INTERNAL_TRANSFER"

    owner_clean = re.sub(r"\s+", " ", owner_name.strip().lower())
    if owner_clean:
        self_patterns = (
            f"to {owner_clean}",
            f"a {owner_clean}",
            f"from {owner_clean}",
            f"da {owner_clean}",
            f"pagamento da {owner_clean}",
            f"payment from {owner_clean}",
            f"bonifico a {owner_clean}",
            f"bonifico a favore di {owner_clean}",
            f"giroconto {owner_clean}",
        )
        if desc_low == owner_clean or desc_low in self_patterns or any(p in desc_low for p in self_patterns[4:]):
            return "FILTERED_SELF_TRANSFER"

    return None
