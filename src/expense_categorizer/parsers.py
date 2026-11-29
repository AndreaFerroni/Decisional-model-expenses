"""Bank statement parsers (Revolut IT/EN TSV/CSV and generic bank CSV/TSV)."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


@dataclass(frozen=True)
class ParsedTransaction:
    """Normalized transaction row parsed from a bank statement."""

    date: str
    description: str
    amount: float
    direction: str  # "IN" or "OUT"
    tx_type: str = ""
    product: str = ""
    state: str = "COMPLETED"
    currency: str = "EUR"


def _pick_field(row: Dict[str, str], candidates: tuple[str, ...]) -> str:
    lowered = {k.strip().lower(): v for k, v in row.items() if k is not None}
    for cand in candidates:
        if cand in lowered and lowered[cand] is not None:
            return str(lowered[cand]).strip()
    return ""


def _parse_amount(raw: str) -> Optional[float]:
    txt = raw.strip().replace("\u00a0", "").replace(" ", "")
    if not txt:
        return None
    # Handle European thousands/decimal formats cleanly (e.g., "-1.234,56" or "-18,45")
    if "," in txt and "." in txt:
        if txt.rfind(",") > txt.rfind("."):
            txt = txt.replace(".", "").replace(",", ".")
        else:
            txt = txt.replace(",", "")
    elif "," in txt:
        txt = txt.replace(",", ".")
    txt = txt.replace("€", "").replace("$", "").replace("£", "")
    try:
        return float(txt)
    except ValueError:
        return None


def parse_statement(path: Path) -> List[ParsedTransaction]:
    """Parse a Revolut TSV/CSV or generic bank CSV/TSV into `ParsedTransaction` records."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Statement file not found: {path}")

    with path.open("r", encoding="utf-8-sig", errors="replace") as fh:
        sample = fh.read(4096)
        fh.seek(0)
        delimiter = "\t" if sample.count("\t") >= sample.count(",") and "\t" in sample else ","
        if ";" in sample and delimiter == "," and sample.count(";") > sample.count(","):
            delimiter = ";"
        reader = csv.DictReader(fh, delimiter=delimiter)
        rows = list(reader)

    parsed: List[ParsedTransaction] = []
    for row in rows:
        desc = _pick_field(row, ("descrizione", "description", "causale", "merchant", "narrative", "memo"))
        raw_amt = _pick_field(row, ("importo", "amount", "valore", "value"))
        amt = _parse_amount(raw_amt)
        if amt is None or not desc:
            continue

        tx_type = _pick_field(row, ("tipo", "type", "operazione"))
        product = _pick_field(row, ("prodotto", "product", "conto", "account"))
        state = _pick_field(row, ("stato", "state", "status")).upper() or "COMPLETED"
        date = _pick_field(
            row,
            ("data di completamento", "completed date", "data di inizio", "started date", "data", "date"),
        )
        currency = _pick_field(row, ("valuta", "currency")) or "EUR"
        explicit_dir = _pick_field(row, ("direzione", "direction")).upper()
        if explicit_dir in ("IN", "OUT"):
            direction = explicit_dir
        else:
            direction = "IN" if amt > 0 else "OUT"

        parsed.append(
            ParsedTransaction(
                date=date,
                description=desc,
                amount=abs(amt),
                direction=direction,
                tx_type=tx_type,
                product=product,
                state=state,
                currency=currency,
            )
        )

    return parsed
