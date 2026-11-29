"""Persistent 2-Level SQLite Continual Learning Memory (Level 0 Rule Cache + Level 1 k-NN 384D)."""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np


@dataclass(frozen=True)
class Level1Match:
    """Nearest-neighbor prototype hit returned by Level 1 vector memory."""

    category_id: str
    direction: str
    is_custom: bool
    similarity: float
    raw_text: str


class SQLiteContinualMemory:
    """Two-tier local continual-learning memory backed by SQLite.

    - Level 0 (`level0_rules`): exact deterministic `(merchant_key, direction) -> category_id`
      cache (< 0.1 ms lookup).
    - Level 1 (`level1_prototypes`): 384-dimensional float32 normalized prototype embeddings
      searched via vectorized cosine similarity (k-NN) for unseen string variants and
      user-defined custom categories.
    - Also persists permanent `fold_in_mappings` and `custom_categories` across sessions.
    """

    def __init__(self, db_path: Union[str, Path] = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._init_schema()
        self._proto_cache_dirty = True
        self._cached_vectors: Dict[str, np.ndarray] = {}
        self._cached_meta: Dict[str, List[Tuple[str, bool, str]]] = {}

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS level0_rules (
                    merchant_key TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    category_id TEXT NOT NULL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (merchant_key, direction)
                );

                CREATE TABLE IF NOT EXISTS level1_prototypes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    category_id TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    is_custom INTEGER NOT NULL DEFAULT 0,
                    raw_text TEXT NOT NULL DEFAULT '',
                    vector BLOB NOT NULL,
                    created_at REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_level1_dir
                    ON level1_prototypes (direction);

                CREATE TABLE IF NOT EXISTS fold_in_mappings (
                    source_micro TEXT PRIMARY KEY,
                    target_category TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS custom_categories (
                    category_id TEXT PRIMARY KEY,
                    label TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                """
            )

    def close(self) -> None:
        self._conn.close()

    # ------------------------------------------------------------------
    # Level 0: Exact Normalized Merchant Key Cache
    # ------------------------------------------------------------------

    def get_level0(self, merchant_key: str, direction: str) -> Optional[str]:
        if not merchant_key:
            return None
        row = self._conn.execute(
            "SELECT category_id FROM level0_rules WHERE merchant_key = ? AND direction = ?",
            (merchant_key, direction.upper()),
        ).fetchone()
        return str(row[0]) if row else None

    def set_level0(self, merchant_key: str, direction: str, category_id: str) -> None:
        if not merchant_key:
            return
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO level0_rules (merchant_key, direction, category_id, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(merchant_key, direction)
                DO UPDATE SET category_id = excluded.category_id, updated_at = excluded.updated_at
                """,
                (merchant_key, direction.upper(), category_id, time.time()),
            )

    # ------------------------------------------------------------------
    # Level 1: 384D Vector Prototype Memory (k-NN)
    # ------------------------------------------------------------------

    def add_prototype(
        self,
        vector: Sequence[float] | np.ndarray,
        category_id: str,
        direction: str,
        is_custom: bool = False,
        raw_text: str = "",
    ) -> None:
        vec = np.asarray(vector, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec = vec / norm
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO level1_prototypes
                    (category_id, direction, is_custom, raw_text, vector, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    category_id,
                    direction.upper(),
                    1 if is_custom else 0,
                    raw_text,
                    vec.astype(np.float32).tobytes(),
                    time.time(),
                ),
            )
        self._proto_cache_dirty = True

    def _refresh_proto_cache(self) -> None:
        if not self._proto_cache_dirty:
            return
        by_dir_vecs: Dict[str, List[np.ndarray]] = {"IN": [], "OUT": []}
        by_dir_meta: Dict[str, List[Tuple[str, bool, str]]] = {"IN": [], "OUT": []}

        rows = self._conn.execute(
            "SELECT category_id, direction, is_custom, raw_text, vector FROM level1_prototypes"
        ).fetchall()
        for cat_id, direction, is_custom, raw_text, blob in rows:
            d = str(direction).upper()
            if d not in by_dir_vecs:
                by_dir_vecs[d] = []
                by_dir_meta[d] = []
            vec = np.frombuffer(blob, dtype=np.float32).copy()
            by_dir_vecs[d].append(vec)
            by_dir_meta[d].append((str(cat_id), bool(is_custom), str(raw_text)))

        self._cached_vectors = {
            d: (np.vstack(vecs) if vecs else np.zeros((0, 384), dtype=np.float32))
            for d, vecs in by_dir_vecs.items()
        }
        self._cached_meta = by_dir_meta
        self._proto_cache_dirty = False

    def search_level1(
        self,
        tx_vec: np.ndarray,
        direction: str,
        top_k: int = 3,
    ) -> Optional[Level1Match]:
        """Find best matching prototype via cosine similarity (with top-k weighted vote)."""
        self._refresh_proto_cache()
        dir_key = direction.upper()
        mat = self._cached_vectors.get(dir_key)
        meta = self._cached_meta.get(dir_key)
        if mat is None or mat.shape[0] == 0 or not meta:
            return None

        q = np.asarray(tx_vec, dtype=np.float32).reshape(-1)
        sims = mat @ q
        best_idx = int(np.argmax(sims))
        best_sim = float(sims[best_idx])
        cat_id, is_custom, raw_text = meta[best_idx]

        # If multiple prototypes exist, check consensus among top-k high-similarity neighbors
        if mat.shape[0] > 1 and top_k > 1:
            k_eff = min(top_k, mat.shape[0])
            top_indices = np.argpartition(-sims, k_eff - 1)[:k_eff]
            # Only boost consensus when the single nearest neighbor isn't already dominant
            if best_sim < 0.90:
                scores_by_cat: Dict[str, float] = {}
                for idx in top_indices:
                    s = float(sims[int(idx)])
                    if s >= best_sim - 0.06 and s > 0:
                        c_id = meta[int(idx)][0]
                        scores_by_cat[c_id] = scores_by_cat.get(c_id, 0.0) + s
                if scores_by_cat:
                    winner_cat = max(scores_by_cat.items(), key=lambda kv: kv[1])[0]
                    for idx in top_indices:
                        c_id, cust, r_txt = meta[int(idx)]
                        if c_id == winner_cat:
                            cat_id, is_custom, raw_text = c_id, cust, r_txt
                            break

        return Level1Match(
            category_id=cat_id,
            direction=dir_key,
            is_custom=is_custom,
            similarity=best_sim,
            raw_text=raw_text,
        )

    # ------------------------------------------------------------------
    # Fold-In Mappings & Custom User Categories
    # ------------------------------------------------------------------

    def set_fold_in(self, source_micro: str, target_category: str) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO fold_in_mappings (source_micro, target_category, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(source_micro)
                DO UPDATE SET target_category = excluded.target_category, updated_at = excluded.updated_at
                """,
                (source_micro, target_category, time.time()),
            )

    def get_fold_in(self, source_micro: str) -> Optional[str]:
        row = self._conn.execute(
            "SELECT target_category FROM fold_in_mappings WHERE source_micro = ?",
            (source_micro,),
        ).fetchone()
        return str(row[0]) if row else None

    def list_fold_ins(self) -> Dict[str, str]:
        rows = self._conn.execute(
            "SELECT source_micro, target_category FROM fold_in_mappings"
        ).fetchall()
        return {str(src): str(dst) for src, dst in rows}

    def register_custom_category(self, category_id: str, label: str, direction: str = "OUT") -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO custom_categories (category_id, label, direction, created_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(category_id)
                DO UPDATE SET label = excluded.label, direction = excluded.direction
                """,
                (category_id, label, direction.upper(), time.time()),
            )

    def is_custom_category(self, category_id: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM custom_categories WHERE category_id = ?",
            (category_id,),
        ).fetchone()
        return row is not None

    def list_custom_categories(self) -> Dict[str, str]:
        rows = self._conn.execute(
            "SELECT category_id, label FROM custom_categories"
        ).fetchall()
        return {str(cid): str(lbl) for cid, lbl in rows}

    def stats(self) -> Dict[str, int]:
        l0 = self._conn.execute("SELECT COUNT(*) FROM level0_rules").fetchone()[0]
        l1 = self._conn.execute("SELECT COUNT(*) FROM level1_prototypes").fetchone()[0]
        fi = self._conn.execute("SELECT COUNT(*) FROM fold_in_mappings").fetchone()[0]
        cu = self._conn.execute("SELECT COUNT(*) FROM custom_categories").fetchone()[0]
        return {
            "level0_rules": int(l0),
            "level1_prototypes": int(l1),
            "fold_in_mappings": int(fi),
            "custom_categories": int(cu),
        }
