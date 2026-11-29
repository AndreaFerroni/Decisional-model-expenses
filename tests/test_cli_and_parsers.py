"""Tests for statement parsing, European number formatting, and CLI commands."""

from pathlib import Path

from expense_categorizer.cli import main
from expense_categorizer.parsers import _parse_amount, parse_statement
from expense_categorizer.preprocessing import detect_internal_liquidity


ROOT = Path(__file__).resolve().parent.parent
SAMPLE_TSV = ROOT / "data" / "sample_statement.tsv"
ARTIFACT_DIR = ROOT / "artifacts" / "onnx_int8"


def test_parse_amount_european_formats() -> None:
    assert _parse_amount("-18,45") == -18.45
    assert _parse_amount("1.234,56") == 1234.56
    assert _parse_amount("-1,234.56") == -1234.56
    assert _parse_amount("2400.00") == 2400.0
    assert _parse_amount("") is None


def test_parse_sample_statement_and_internal_liquidity() -> None:
    assert SAMPLE_TSV.exists()
    rows = parse_statement(SAMPLE_TSV)
    assert len(rows) >= 70
    assert any(r.direction == "IN" for r in rows)
    assert any(r.direction == "OUT" for r in rows)

    liquidity_hits = [
        detect_internal_liquidity(r.description, r.tx_type, r.product, owner_name="Mario Rossi")
        for r in rows
    ]
    assert sum(1 for hit in liquidity_hits if hit is not None) >= 5


def test_cli_predict_and_classify() -> None:
    rc_predict = main(
        [
            "predict",
            "ESSELUNGA MILANO",
            "--amount",
            "42.50",
            "--direction",
            "OUT",
            "--onnx-dir",
            str(ARTIFACT_DIR),
        ]
    )
    assert rc_predict == 0

    rc_classify = main(
        [
            "classify",
            "--input",
            str(SAMPLE_TSV),
            "--owner-name",
            "Mario Rossi",
            "--onnx-dir",
            str(ARTIFACT_DIR),
        ]
    )
    assert rc_classify == 0
