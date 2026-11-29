"""Tests for OnDeviceDualScopeCategorizer covering all 4 decision states & SQLite continual learning."""

from expense_categorizer.encoders import MockBiEncoder
from expense_categorizer.engine import OnDeviceDualScopeCategorizer
from expense_categorizer.taxonomy import ALL_MICROS


def test_all_four_dual_scope_states_and_continual_learning() -> None:
    encoder = MockBiEncoder(dim=384)
    user_enabled = [m for m in ALL_MICROS if m != "vices_tobacco"]

    cat = OnDeviceDualScopeCategorizer(
        encoder=encoder,
        enabled_user_categories=user_enabled,
        user_mode="analytical",
        auto_threshold=0.20,
        suggest_threshold=0.20,
        suggest_margin=0.03,
        user_proto_threshold=0.68,
        custom_proto_threshold=0.45,
    )
    try:
        # 1. AUTO_ASSIGN + minimalist macro rollup
        res_auto = cat.categorize("ESSELUNGA SUPERMERCATO ALIMENTARI SPESA", 42.30, "OUT")
        assert res_auto.status == OnDeviceDualScopeCategorizer.STATE_AUTO_ASSIGN
        assert res_auto.micro_category == "food_groceries"

        cat.user_mode = "minimalist"
        res_rollup = cat.categorize("ESSELUNGA SUPERMERCATO ALIMENTARI SPESA", 42.30, "OUT")
        assert res_rollup.display_category == "food_dining"
        cat.user_mode = "analytical"

        # 2. SUGGEST_MISSING_CATEGORY -> permanent fold-in
        res_suggest = cat.categorize("POS TABACCHERIA CENTRALE IQOS ROMA", 6.50, "OUT")
        assert res_suggest.status == OnDeviceDualScopeCategorizer.STATE_SUGGEST_MISSING
        assert res_suggest.suggested_category == "vices_tobacco"

        cat.add_fold_in_mapping("vices_tobacco", "leisure_entertainment")
        res_folded = cat.categorize("POS TABACCHERIA CENTRALE IQOS ROMA", 6.50, "OUT")
        assert res_folded.status == OnDeviceDualScopeCategorizer.STATE_AUTO_ASSIGN
        assert res_folded.assigned_category == "leisure_entertainment"

        # 3. ASK_USER_HITL -> feedback stored in Level 0 & Level 1
        res_hitl = cat.categorize("POS XYZZY99 QWERTZ77", 19.00, "OUT")
        assert res_hitl.status == OnDeviceDualScopeCategorizer.STATE_ASK_USER_HITL

        cat.record_user_feedback("POS XYZZY99 QWERTZ77", 19.00, "OUT", "shopping_general_marketplace")
        res_lvl0 = cat.categorize("PAGAMENTO CARTA N. ***991 XYZZY99 QWERTZ77", 22.00, "OUT")
        assert res_lvl0.status == OnDeviceDualScopeCategorizer.STATE_AUTO_ASSIGN
        assert res_lvl0.source == "LEVEL_0_RULE_CACHE"

        res_lvl1 = cat.categorize("XYZZY99 QWERTZ77 ONLINE SHOP", 18.50, "OUT")
        assert res_lvl1.status == OnDeviceDualScopeCategorizer.STATE_AUTO_ASSIGN
        assert res_lvl1.source == "LEVEL_1_USER_PROTOTYPE"

        # 4. CUSTOM_USER_CATEGORY
        cat.add_custom_category(
            "custom_analog_photo",
            ["sviluppo rullini fotografia analogica pellicola kodak camera oscura"],
            direction="OUT",
            label="Analog Photography",
        )
        res_custom = cat.categorize("POS SVILUPPO RULLINI PELLICOLA KODAK", 28.00, "OUT")
        assert res_custom.status == OnDeviceDualScopeCategorizer.STATE_CUSTOM_CATEGORY
        assert res_custom.assigned_category == "custom_analog_photo"
        assert res_custom.display_label == "Analog Photography"
    finally:
        cat.close()
