"""On-Device Dual-Scope Categorization Engine (`C_all` vs `C_user`) with 2-Level SQLite Memory."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

from .encoders import ONNXBiEncoder
from .memory import SQLiteContinualMemory
from .preprocessing import format_transaction_input, normalize_merchant_key
from .taxonomy import (
    ALL_MICROS,
    MACRO_TO_MICROS,
    MICRO_TO_IDX,
    MICRO_TO_MACRO,
    TAXONOMY,
    get_macro_label,
    get_micro_label,
)


@dataclass
class CategorizationResult:
    """Structured decision returned by `OnDeviceDualScopeCategorizer`."""

    status: str  # AUTO_ASSIGN | SUGGEST_MISSING_CATEGORY | ASK_USER_HITL | CUSTOM_USER_CATEGORY
    assigned_category: Optional[str]
    display_category: Optional[str]
    display_label: Optional[str]
    micro_category: Optional[str]
    macro_category: Optional[str]
    confidence: float
    margin: float
    source: str
    merchant_key: str
    suggested_category: Optional[str] = None
    suggested_label: Optional[str] = None
    fallback_user_category: Optional[str] = None
    top_k_candidates: List[Tuple[str, float]] = field(default_factory=list)


class OnDeviceDualScopeCategorizer:
    """Hybrid On-Device Decision Engine (Level 0 SQLite -> Level 1 k-NN 384D -> Dual-Scope Bi-Encoder).

    Decision states:
      1. `AUTO_ASSIGN`: High-confidence match inside `C_user` (or via Level 0 / Level 1 / Fold-in).
         Supports automatic Macro rollup when `user_mode="minimalist"`.
      2. `SUGGEST_MISSING_CATEGORY`: Zero-LLM detector when `c*_global not in C_user` wins with
         high confidence (`>= suggest_threshold`) and clear margin (`>= suggest_margin`) over `C_user`.
      3. `ASK_USER_HITL`: Low confidence / ambiguous counterparty -> surfaces top-k candidates for user
         confirmation, which immediately updates Level 0 + Level 1 SQLite memory.
      4. `CUSTOM_USER_CATEGORY`: Matches a user-defined custom category via Level 0 or Level 1 384D k-NN.
    """

    STATE_AUTO_ASSIGN = "AUTO_ASSIGN"
    STATE_SUGGEST_MISSING = "SUGGEST_MISSING_CATEGORY"
    STATE_ASK_USER_HITL = "ASK_USER_HITL"
    STATE_CUSTOM_CATEGORY = "CUSTOM_USER_CATEGORY"

    def __init__(
        self,
        encoder: Any,
        enabled_user_categories: Optional[Iterable[str]] = None,
        user_mode: str = "analytical",  # "analytical" | "minimalist"
        lang: str = "it",
        db_path: Union[str, Path] = ":memory:",
        auto_threshold: Optional[float] = None,
        suggest_threshold: Optional[float] = None,
        suggest_margin: Optional[float] = None,
        user_proto_threshold: float = 0.78,
        custom_proto_threshold: float = 0.72,
        precomputed_cat_embeddings: Optional[Dict[str, Sequence[float]]] = None,
        onnx_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        self.encoder = encoder
        self.user_mode = user_mode
        self.lang = lang
        self.memory = SQLiteContinualMemory(db_path=db_path)

        self.enabled_user_categories: Set[str] = (
            set(enabled_user_categories) if enabled_user_categories is not None else set(ALL_MICROS)
        )

        # Auto-load precomputed embeddings and calibrated thresholds from taxonomy_embeddings.json if available
        meta: Optional[Dict[str, Any]] = None
        candidate_dir = Path(onnx_dir) if onnx_dir is not None else getattr(encoder, "onnx_dir", None)
        if candidate_dir is not None:
            meta_file = Path(candidate_dir) / "taxonomy_embeddings.json"
            if meta_file.exists():
                meta = json.loads(meta_file.read_text(encoding="utf-8"))

        cal = (meta or {}).get("calibrated_thresholds", {})
        self.auto_threshold = float(auto_threshold if auto_threshold is not None else cal.get("auto_threshold", 0.35))
        self.suggest_threshold = float(suggest_threshold if suggest_threshold is not None else cal.get("suggest_threshold", 0.45))
        self.suggest_margin = float(suggest_margin if suggest_margin is not None else cal.get("suggest_margin", 0.05))
        self.user_proto_threshold = float(user_proto_threshold)
        self.custom_proto_threshold = float(custom_proto_threshold)

        if precomputed_cat_embeddings is not None:
            proto_mat = np.array([precomputed_cat_embeddings[m] for m in ALL_MICROS], dtype=np.float32)
        elif meta is not None and "category_embeddings" in meta:
            proto_mat = np.array([meta["category_embeddings"][m] for m in ALL_MICROS], dtype=np.float32)
        else:
            proto_mat = np.asarray(self.encoder.encode([TAXONOMY[m] for m in ALL_MICROS]), dtype=np.float32)

        norms = np.clip(np.linalg.norm(proto_mat, axis=1, keepdims=True), 1e-12, None)
        self.proto_matrix: np.ndarray = (proto_mat / norms).astype(np.float32)

    @classmethod
    def from_onnx_dir(
        cls,
        onnx_dir: Union[str, Path],
        **kwargs: Any,
    ) -> "OnDeviceDualScopeCategorizer":
        """Convenience constructor loading `ONNXBiEncoder` and `taxonomy_embeddings.json`."""
        encoder = ONNXBiEncoder(onnx_dir=onnx_dir)
        return cls(encoder=encoder, onnx_dir=onnx_dir, **kwargs)

    def close(self) -> None:
        self.memory.close()

    def enable_category(self, micro_cat: str) -> None:
        if micro_cat not in MICRO_TO_MACRO:
            raise ValueError(f"Unknown canonical micro category: {micro_cat}")
        self.enabled_user_categories.add(micro_cat)

    def add_fold_in_mapping(self, global_micro_cat: str, target_category: str) -> None:
        """Persist permanent fold-in mapping from a hidden micro category to an active category."""
        if global_micro_cat not in MICRO_TO_MACRO:
            raise ValueError(f"Unknown global micro category: {global_micro_cat}")
        if target_category not in MICRO_TO_MACRO and target_category not in MACRO_TO_MICROS:
            raise ValueError(f"Unknown fold-in target category: {target_category}")
        self.memory.set_fold_in(global_micro_cat, target_category)

    def add_custom_category(
        self,
        custom_id: str,
        description_or_examples: Sequence[str],
        direction: str = "OUT",
        label: Optional[str] = None,
    ) -> None:
        """Register a user-defined custom category without retraining the ONNX model."""
        self.memory.register_custom_category(custom_id, label or custom_id, direction=direction)
        vecs = np.asarray(self.encoder.encode(list(description_or_examples)), dtype=np.float32)
        for txt, vec in zip(description_or_examples, vecs):
            self.memory.add_prototype(
                vector=vec,
                category_id=custom_id,
                direction=direction,
                is_custom=True,
                raw_text=txt,
            )

    def record_user_feedback(
        self,
        raw_text: str,
        amount: Optional[float],
        direction: str,
        chosen_category: str,
        is_custom: Optional[bool] = None,
    ) -> None:
        """Persist user correction into both Level 0 (SQLite cache) and Level 1 (384D k-NN)."""
        dir_tag = direction.strip().upper()
        merchant_key = normalize_merchant_key(raw_text)
        if merchant_key:
            self.memory.set_level0(merchant_key, dir_tag, chosen_category)

        model_input = format_transaction_input(raw_text, amount=amount, direction=dir_tag)
        vec = np.asarray(self.encoder.encode([model_input])[0], dtype=np.float32)
        custom_flag = (
            (chosen_category not in MICRO_TO_MACRO and chosen_category not in MACRO_TO_MICROS)
            if is_custom is None
            else bool(is_custom)
        )
        if custom_flag:
            self.memory.register_custom_category(chosen_category, chosen_category, direction=dir_tag)

        self.memory.add_prototype(
            vector=vec,
            category_id=chosen_category,
            direction=dir_tag,
            is_custom=custom_flag,
            raw_text=raw_text,
        )

    def _resolve_display(self, category_id: str) -> Tuple[str, Optional[str], str]:
        if category_id in MACRO_TO_MICROS:
            return category_id, category_id, get_macro_label(category_id, self.lang)
        if category_id not in MICRO_TO_MACRO:
            custom_lbl = self.memory.list_custom_categories().get(category_id, category_id)
            return category_id, None, custom_lbl
        macro = MICRO_TO_MACRO[category_id]
        if self.user_mode == "minimalist":
            return macro, macro, get_macro_label(macro, self.lang)
        return category_id, macro, get_micro_label(category_id, self.lang)

    def _decide_from_vector(
        self,
        tx_vec: np.ndarray,
        dir_tag: str,
        merchant_key: str,
    ) -> CategorizationResult:
        # Level 1: User Prototype Vector Memory (k-NN 384D)
        proto_hit = self.memory.search_level1(tx_vec, dir_tag)
        if proto_hit is not None:
            if proto_hit.is_custom and proto_hit.similarity >= self.custom_proto_threshold:
                custom_lbl = self.memory.list_custom_categories().get(proto_hit.category_id, proto_hit.category_id)
                return CategorizationResult(
                    status=self.STATE_CUSTOM_CATEGORY,
                    assigned_category=proto_hit.category_id,
                    display_category=proto_hit.category_id,
                    display_label=custom_lbl,
                    micro_category=None,
                    macro_category=None,
                    confidence=proto_hit.similarity,
                    margin=0.0,
                    source="LEVEL_1_USER_PROTOTYPE_CUSTOM",
                    merchant_key=merchant_key,
                )
            if not proto_hit.is_custom and proto_hit.similarity >= self.user_proto_threshold:
                display_cat, macro_cat, display_lbl = self._resolve_display(proto_hit.category_id)
                return CategorizationResult(
                    status=self.STATE_AUTO_ASSIGN,
                    assigned_category=proto_hit.category_id,
                    display_category=display_cat,
                    display_label=display_lbl,
                    micro_category=proto_hit.category_id if proto_hit.category_id in MICRO_TO_MACRO else None,
                    macro_category=macro_cat,
                    confidence=proto_hit.similarity,
                    margin=0.0,
                    source="LEVEL_1_USER_PROTOTYPE",
                    merchant_key=merchant_key,
                )

        # Level 2: Dual-Scope Bi-Encoder Evaluation (C_all vs C_user) in < 0.02 ms
        sims = self.proto_matrix @ tx_vec
        ranked = np.argsort(-sims)
        global_scores = [(ALL_MICROS[int(i)], float(sims[int(i)])) for i in ranked]
        c_global_best, score_global = global_scores[0]
        second_global_score = global_scores[1][1] if len(global_scores) > 1 else 0.0
        global_margin = score_global - second_global_score

        user_scores = [(m, s) for m, s in global_scores if m in self.enabled_user_categories]
        c_user_best, score_user = user_scores[0] if user_scores else (c_global_best, score_global)

        # 1) Permanent fold-in mapping
        folded_target = self.memory.get_fold_in(c_global_best)
        if folded_target is not None and score_global >= self.auto_threshold:
            display_cat, macro_cat, display_lbl = self._resolve_display(folded_target)
            return CategorizationResult(
                status=self.STATE_AUTO_ASSIGN,
                assigned_category=folded_target,
                display_category=display_cat,
                display_label=display_lbl,
                micro_category=folded_target if folded_target in MICRO_TO_MACRO else None,
                macro_category=macro_cat,
                confidence=score_global,
                margin=global_margin,
                source=f"FOLD_IN_MAPPING({c_global_best}->{folded_target})",
                merchant_key=merchant_key,
                top_k_candidates=global_scores[:3],
            )

        # 2) Global top-1 is enabled in C_user and passes auto_threshold
        if c_global_best in self.enabled_user_categories and score_global >= self.auto_threshold:
            display_cat, macro_cat, display_lbl = self._resolve_display(c_global_best)
            return CategorizationResult(
                status=self.STATE_AUTO_ASSIGN,
                assigned_category=c_global_best,
                display_category=display_cat,
                display_label=display_lbl,
                micro_category=c_global_best,
                macro_category=macro_cat,
                confidence=score_global,
                margin=global_margin,
                source="BIENCODER_DUAL_SCOPE",
                merchant_key=merchant_key,
                top_k_candidates=user_scores[:3],
            )

        # 3) Missing Category Detector (Zero-LLM Suggestion)
        if (
            c_global_best not in self.enabled_user_categories
            and score_global >= self.suggest_threshold
            and (score_global - score_user) >= self.suggest_margin
        ):
            return CategorizationResult(
                status=self.STATE_SUGGEST_MISSING,
                assigned_category=None,
                display_category=None,
                display_label=None,
                micro_category=None,
                macro_category=MICRO_TO_MACRO[c_global_best],
                confidence=score_global,
                margin=score_global - score_user,
                source="DUAL_SCOPE_MISSING_CAT_DETECTOR",
                merchant_key=merchant_key,
                suggested_category=c_global_best,
                suggested_label=get_micro_label(c_global_best, self.lang),
                fallback_user_category=c_user_best,
                top_k_candidates=global_scores[:3],
            )

        # 4) User-scope fallback above auto_threshold
        if user_scores and score_user >= self.auto_threshold:
            user_margin = score_user - (user_scores[1][1] if len(user_scores) > 1 else 0.0)
            display_cat, macro_cat, display_lbl = self._resolve_display(c_user_best)
            return CategorizationResult(
                status=self.STATE_AUTO_ASSIGN,
                assigned_category=c_user_best,
                display_category=display_cat,
                display_label=display_lbl,
                micro_category=c_user_best,
                macro_category=macro_cat,
                confidence=score_user,
                margin=user_margin,
                source="BIENCODER_USER_SCOPE",
                merchant_key=merchant_key,
                top_k_candidates=user_scores[:3],
            )

        # 5) Low confidence -> Human-in-the-Loop confirmation
        return CategorizationResult(
            status=self.STATE_ASK_USER_HITL,
            assigned_category=None,
            display_category=None,
            display_label=None,
            micro_category=None,
            macro_category=None,
            confidence=max(score_user, score_global),
            margin=global_margin,
            source="LOW_CONFIDENCE_HITL",
            merchant_key=merchant_key,
            top_k_candidates=(user_scores[:3] if user_scores else global_scores[:3]),
        )

    def categorize(
        self,
        raw_text: str,
        amount: Optional[float] = None,
        direction: Optional[str] = None,
    ) -> CategorizationResult:
        """Categorize a single transaction through Level 0 -> Level 1 -> Dual-Scope Bi-Encoder."""
        return self.categorize_batch([(raw_text, amount, direction)])[0]

    def categorize_batch(
        self,
        items: Sequence[Tuple[str, Optional[float], Optional[str]]],
    ) -> List[CategorizationResult]:
        """Vectorized batch categorization: Level 0 hits skip ONNX; misses encode in one batch."""
        results: List[Optional[CategorizationResult]] = [None] * len(items)
        encode_indices: List[int] = []
        encode_inputs: List[str] = []
        encode_meta: List[Tuple[str, str]] = []

        for idx, (raw_text, amount, direction) in enumerate(items):
            model_input = format_transaction_input(raw_text, amount=amount, direction=direction)
            dir_tag = "IN" if model_input.startswith("[IN") else "OUT"
            merchant_key = normalize_merchant_key(raw_text)

            cached_cat = self.memory.get_level0(merchant_key, dir_tag)
            if cached_cat is not None:
                is_custom = (
                    cached_cat not in MICRO_TO_MACRO
                    and cached_cat not in MACRO_TO_MICROS
                )
                display_cat, macro_cat, display_lbl = self._resolve_display(cached_cat)
                results[idx] = CategorizationResult(
                    status=self.STATE_CUSTOM_CATEGORY if is_custom else self.STATE_AUTO_ASSIGN,
                    assigned_category=cached_cat,
                    display_category=display_cat,
                    display_label=display_lbl,
                    micro_category=None if is_custom or cached_cat in MACRO_TO_MICROS else cached_cat,
                    macro_category=macro_cat,
                    confidence=1.0,
                    margin=1.0,
                    source="LEVEL_0_RULE_CACHE",
                    merchant_key=merchant_key,
                )
            else:
                encode_indices.append(idx)
                encode_inputs.append(model_input)
                encode_meta.append((dir_tag, merchant_key))

        if encode_inputs:
            tx_vecs = np.asarray(self.encoder.encode(encode_inputs), dtype=np.float32)
            for vec, out_idx, (dir_tag, merchant_key) in zip(tx_vecs, encode_indices, encode_meta):
                norm = float(np.linalg.norm(vec))
                if norm > 1e-12:
                    vec = vec / norm
                results[out_idx] = self._decide_from_vector(vec, dir_tag=dir_tag, merchant_key=merchant_key)

        return [r for r in results if r is not None]
