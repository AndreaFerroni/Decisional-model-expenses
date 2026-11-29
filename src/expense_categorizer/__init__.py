"""On-device banking expense categorizer package."""

from .encoders import MockBiEncoder, ONNXBiEncoder
from .engine import CategorizationResult, OnDeviceDualScopeCategorizer
from .memory import SQLiteContinualMemory
from .parsers import ParsedTransaction, parse_statement
from .preprocessing import (
    amount_to_bucket,
    detect_internal_liquidity,
    format_transaction_input,
    normalize_merchant_key,
)
from .taxonomy import (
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

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "ALL_MICROS",
    "MACRO_LABELS_EN",
    "MACRO_LABELS_IT",
    "MACRO_TO_MICROS",
    "MICRO_LABELS_EN",
    "MICRO_LABELS_IT",
    "MICRO_TO_IDX",
    "MICRO_TO_MACRO",
    "TAXONOMY",
    "get_macro_label",
    "get_micro_label",
    "amount_to_bucket",
    "detect_internal_liquidity",
    "format_transaction_input",
    "normalize_merchant_key",
    "ONNXBiEncoder",
    "MockBiEncoder",
    "SQLiteContinualMemory",
    "CategorizationResult",
    "OnDeviceDualScopeCategorizer",
    "ParsedTransaction",
    "parse_statement",
]
