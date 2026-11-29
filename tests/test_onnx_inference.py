"""Integration tests for ONNX INT8 inference, dynamic padding parity, and Dual-Scope loading."""

from pathlib import Path

import numpy as np

from expense_categorizer.encoders import ONNXBiEncoder
from expense_categorizer.engine import OnDeviceDualScopeCategorizer


ARTIFACT_DIR = Path(__file__).resolve().parent.parent / "artifacts" / "onnx_int8"


def test_onnx_encoder_normalization_and_batch_parity() -> None:
    enc = ONNXBiEncoder(ARTIFACT_DIR)
    texts = [
        "OUT | MED | ESSELUNGA MILANO",
        "OUT | LARGE | ENEL ENERGIA S.P.A.",
        "IN | XL | BONIFICO STIPENDIO ACME SRL",
    ]
    batch_vecs = enc.encode(texts)
    assert batch_vecs.shape == (3, 384)
    assert batch_vecs.dtype == np.float32
    norms = np.linalg.norm(batch_vecs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)

    for idx, txt in enumerate(texts):
        single_vec = enc.encode([txt])[0]
        cos = float(np.dot(single_vec, batch_vecs[idx]))
        assert cos >= 0.95, f"Dynamic padding parity mismatch at idx={idx}: cos={cos}"


def test_onnx_dual_scope_end_to_end_sanity() -> None:
    cat = OnDeviceDualScopeCategorizer.from_onnx_dir(
        ARTIFACT_DIR,
        user_mode="analytical",
        lang="en",
        db_path=":memory:",
    )
    try:
        r_food = cat.categorize("ESSELUNGA SUPERMERCATO MILANO", 45.20, "OUT")
        assert r_food.macro_category == "food_dining"

        r_util = cat.categorize("ADDEBITO SDD ENEL ENERGIA LUCE", 112.00, "OUT")
        assert r_util.macro_category == "home_utilities"

        r_sal = cat.categorize("BONIFICO STIPENDIO MESE CORRENTE", 2100.00, "IN")
        assert r_sal.macro_category == "income_inflow"
    finally:
        cat.close()
