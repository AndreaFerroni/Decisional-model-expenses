"""Tests for persistent 2-level SQLiteContinualMemory (Level 0 + Level 1 384D k-NN)."""

from pathlib import Path

import numpy as np

from expense_categorizer.encoders import MockBiEncoder
from expense_categorizer.memory import SQLiteContinualMemory


def test_sqlite_persistence_across_reopen(tmp_path: Path) -> None:
    db_file = tmp_path / "continual.db"
    encoder = MockBiEncoder(dim=384)

    mem1 = SQLiteContinualMemory(db_file)
    mem1.set_level0("rossi mario affitto", "OUT", "home_rent_mortgage")
    mem1.set_fold_in("vices_tobacco", "leisure_entertainment")
    mem1.register_custom_category("custom_vinyl", "Vinyl Records", direction="OUT")
    vec = encoder.encode_one("[OUT | MED] DISCO VINILE COLLECTOR MILANO")
    mem1.add_prototype(vec, "custom_vinyl", "OUT", is_custom=True, raw_text="DISCO VINILE COLLECTOR MILANO")
    assert mem1.stats() == {
        "level0_rules": 1,
        "level1_prototypes": 1,
        "fold_in_mappings": 1,
        "custom_categories": 1,
    }
    mem1.close()

    # Re-open from disk and verify everything survived
    mem2 = SQLiteContinualMemory(db_file)
    assert mem2.get_level0("rossi mario affitto", "OUT") == "home_rent_mortgage"
    assert mem2.get_level0("rossi mario affitto", "IN") is None
    assert mem2.get_fold_in("vices_tobacco") == "leisure_entertainment"
    assert mem2.is_custom_category("custom_vinyl") is True

    query_vec = encoder.encode_one("[OUT | MED] VINILE COLLECTOR MILANO")
    hit = mem2.search_level1(query_vec, "OUT")
    assert hit is not None
    assert hit.category_id == "custom_vinyl"
    assert hit.is_custom is True
    assert hit.similarity > 0.65
    mem2.close()
