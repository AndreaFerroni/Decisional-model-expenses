"""Tests for the canonical 15 Macro x 53 Micro taxonomy and ONNX prototype matrix."""

import json
from pathlib import Path

import numpy as np

from expense_categorizer.taxonomy import (
    ALL_MICROS,
    MACRO_LABELS_EN,
    MACRO_LABELS_IT,
    MACRO_TO_MICROS,
    MICRO_LABELS_EN,
    MICRO_LABELS_IT,
    MICRO_TO_IDX,
    MICRO_TO_MACRO,
    TAXONOMY,
    get_macro_label,
    get_micro_label,
)


def test_taxonomy_counts_and_bijection() -> None:
    assert len(MACRO_TO_MICROS) == 15
    assert len(ALL_MICROS) == 53
    assert len(set(ALL_MICROS)) == 53
    assert len(MICRO_TO_MACRO) == 53
    assert len(MICRO_TO_IDX) == 53
    assert set(TAXONOMY.keys()) == set(ALL_MICROS)
    assert set(MACRO_LABELS_IT.keys()) == set(MACRO_TO_MICROS.keys())
    assert set(MACRO_LABELS_EN.keys()) == set(MACRO_TO_MICROS.keys())
    assert set(MICRO_LABELS_IT.keys()) == set(ALL_MICROS)
    assert set(MICRO_LABELS_EN.keys()) == set(ALL_MICROS)


def test_label_helpers() -> None:
    assert get_macro_label("food_dining", "it") == "Alimentari & Ristorazione"
    assert get_macro_label("food_dining", "en") == "Food & Dining"
    assert get_micro_label("food_groceries", "it") == "Supermercati & Alimentari"
    assert get_micro_label("food_groceries", "en") == "Groceries & Supermarkets"


def test_taxonomy_embeddings_artifact() -> None:
    meta_path = Path(__file__).resolve().parent.parent / "artifacts/onnx_int8/taxonomy_embeddings.json"
    assert meta_path.exists(), f"Missing {meta_path}"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["micro_ids"] == ALL_MICROS
    mat = np.array([meta["category_embeddings"][m] for m in ALL_MICROS], dtype=np.float32)
    assert mat.shape == (53, 384)
    norms = np.linalg.norm(mat, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3)
