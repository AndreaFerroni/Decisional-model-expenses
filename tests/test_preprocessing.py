"""Tests for `[DIR | BUCKET]` formatting, merchant key normalization, and liquidity filtering."""

import math
import pytest

from expense_categorizer.preprocessing import (
    amount_to_bucket,
    detect_internal_liquidity,
    format_transaction_input,
    normalize_merchant_key,
)


@pytest.mark.parametrize(
    "amount,expected",
    [
        (0.0, "MICRO"),
        (-4.99, "MICRO"),
        (5.0, "SMALL"),
        (24.99, "SMALL"),
        (25.0, "MED"),
        (119.99, "MED"),
        (120.0, "LARGE"),
        (499.99, "LARGE"),
        (500.0, "XL"),
        (-1850.0, "XL"),
    ],
)
def test_amount_to_bucket_boundaries(amount: float, expected: str) -> None:
    assert amount_to_bucket(amount) == expected


def test_format_transaction_input() -> None:
    assert format_transaction_input("POS ESSELUNGA MILANO", 38.50, "OUT") == "[OUT | MED] POS ESSELUNGA MILANO"
    assert format_transaction_input("BAR CENTRALE", -3.20) == "[OUT | MICRO] BAR CENTRALE"
    assert format_transaction_input("ACCREDITO STIPENDIO", 1850.00, "IN") == "[IN | XL] ACCREDITO STIPENDIO"
    assert format_transaction_input("AMZN MKTP IT", None, "OUT") == "[OUT] AMZN MKTP IT"
    assert format_transaction_input("AMZN MKTP IT", math.nan, "OUT") == "[OUT] AMZN MKTP IT"


def test_normalize_merchant_key_preserves_semantic_modifiers() -> None:
    assert normalize_merchant_key("PAGAMENTO POS CARTA *1234 PRESSO ZARA MILANO MI") == "zara milano"
    assert normalize_merchant_key("ZARA HOME PIAZZA SAN BABILA MILANO") == "zara home piazza san babila milano"
    assert normalize_merchant_key("CONAD SUPERSTORE BOLOGNA BO") == "conad superstore bologna"
    assert normalize_merchant_key("PARAFARMACIA CONAD BOLOGNA BO") == "parafarmacia conad bologna"
    assert normalize_merchant_key("CONAD SELF 24H BOLOGNA BO") == "conad self 24h bologna"
    assert normalize_merchant_key("PAYPAL *SPOTIFY AB 884120") == "spotify"


def test_detect_internal_liquidity() -> None:
    assert detect_internal_liquidity("Accredita EUR Fondo Emergenza", prodotto="Risparmi") == "FILTERED_SAVINGS"
    assert detect_internal_liquidity("Da EUR Fondi monetari flessibili", prodotto="Attuale") == "FILTERED_POCKET_OR_MMF"
    assert detect_internal_liquidity("Prelievo di contanti presso Poste", tipo="Prelievo") == "FILTERED_ATM_WITHDRAWAL"
    assert detect_internal_liquidity("Ricarica istantanea con carta", tipo="Ricarica") == "FILTERED_SELF_TOPUP"
    assert detect_internal_liquidity("Pagamento da ACME CAPITAL S.P.A.", tipo="Ricarica") is None
    assert detect_internal_liquidity("To Mario Rossi", tipo="Pagamento", owner_name="Mario Rossi") == "FILTERED_SELF_TRANSFER"
    assert detect_internal_liquidity("To Luca & Sara Verdi", tipo="Pagamento", owner_name="Mario Rossi") is None
