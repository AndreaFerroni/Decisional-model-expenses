"""Bi-Encoder wrappers: fast ONNX INT8 CPU encoder (dynamic padding) & deterministic Mock baseline."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from pathlib import Path
from typing import Protocol, Sequence, Union

import numpy as np


class TextEncoder(Protocol):
    """Protocol implemented by ONNXBiEncoder and MockBiEncoder."""

    def encode(self, texts: Sequence[str], batch_size: int = 128) -> np.ndarray:
        """Encode texts into L2-normalized float32 vectors of shape (N, 384)."""


class ONNXBiEncoder:
    """ONNX Runtime INT8 encoder using `tokenizers` with dynamic batch padding.

    Deliberately avoids importing `torch` or `transformers` at runtime so inference
    remains lightweight (~35 MB RAM overhead) and identical across desktop, mobile,
    and WebAssembly targets.
    """

    def __init__(
        self,
        onnx_dir: Union[str, Path],
        max_length: int = 64,
        intra_op_num_threads: Optional[int] = None,
    ) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.onnx_dir = Path(onnx_dir)
        model_path = self.onnx_dir / "model_quantized_int8.onnx"
        if not model_path.exists():
            model_path = self.onnx_dir / "model.onnx"
        if not model_path.exists():
            raise FileNotFoundError(
                f"No ONNX model found in {self.onnx_dir} "
                "(expected 'model_quantized_int8.onnx' or 'model.onnx')."
            )

        tok_path = self.onnx_dir / "tokenizer.json"
        if not tok_path.exists():
            raise FileNotFoundError(f"Missing tokenizer.json in {self.onnx_dir}")

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if intra_op_num_threads is not None and intra_op_num_threads > 0:
            sess_opts.intra_op_num_threads = intra_op_num_threads

        self.model_path = model_path
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_names = {inp.name for inp in self.session.get_inputs()}

        self.tokenizer = Tokenizer.from_file(str(tok_path))
        pad_id = self.tokenizer.token_to_id("<pad>")
        if pad_id is None:
            pad_id = 1
        self.max_length = int(max_length)
        self.tokenizer.enable_truncation(max_length=self.max_length)
        # Dynamic padding (length=None) pads only to the longest sequence in the batch.
        self.tokenizer.enable_padding(pad_id=int(pad_id), pad_token="<pad>")

    def encode(self, texts: Sequence[str], batch_size: int = 128) -> np.ndarray:
        """Encode input strings into `(len(texts), 384)` L2-normalized float32 embeddings."""
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)

        chunks: list[np.ndarray] = []
        text_list = [str(t) for t in texts]
        for start in range(0, len(text_list), batch_size):
            batch_texts = text_list[start : start + batch_size]
            encoded = self.tokenizer.encode_batch(batch_texts)
            input_ids = np.array([e.ids for e in encoded], dtype=np.int64)
            attention_mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)

            feed = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            if "token_type_ids" in self.input_names:
                feed["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

            last_hidden = self.session.run(None, feed)[0]
            mask_f = np.expand_dims(attention_mask.astype(np.float32), axis=-1)
            summed = np.sum(last_hidden * mask_f, axis=1)
            counts = np.clip(np.sum(mask_f, axis=1), 1e-9, None)
            pooled = summed / counts
            norms = np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12, None)
            chunks.append((pooled / norms).astype(np.float32))

        return np.vstack(chunks)

    def encode_one(self, text: str) -> np.ndarray:
        """Convenience wrapper returning a 1D `(384,)` L2-normalized float32 vector."""
        return self.encode([text], batch_size=1)[0]


from typing import Optional  # noqa: E402


class MockBiEncoder:
    """Deterministic feature-hashing 384D encoder for offline tests and baseline comparison."""

    _STOPWORDS = frozenset({
        "pagamento", "pos", "carta", "presso", "del", "ore", "con", "per", "di",
        "da", "in", "a", "e", "o", "il", "la", "le", "i", "gli", "un", "una",
        "micro", "small", "med", "large", "xl", "n", "aut", "eserc",
    })

    def __init__(self, dim: int = 384) -> None:
        self.dim = int(dim)

    def _add_feature(self, vec: np.ndarray, feat: str, weight: float, probes: int = 1) -> None:
        for p in range(probes):
            digest = hashlib.blake2b(f"{p}:{feat}".encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            idx = val % self.dim
            sign = 1.0 if ((val >> 16) & 1) == 0 else -1.0
            vec[idx] += sign * weight

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        norm_txt = unicodedata.normalize("NFKD", str(text).lower())
        norm_txt = "".join(ch for ch in norm_txt if not unicodedata.combining(ch))

        words = re.findall(r"[a-z0-9_]+", norm_txt)
        for w in words:
            if w in ("in", "out"):
                self._add_feature(vec, f"dir:{w}", 2.2, probes=2)
                continue
            if w in self._STOPWORDS or w.isdigit():
                continue
            weight = 3.2 if len(w) >= 4 else 1.8
            self._add_feature(vec, f"w:{w}", weight, probes=3)
            if len(w) >= 5:
                for i in range(len(w) - 3):
                    self._add_feature(vec, f"c4:{w[i:i+4]}", 0.35, probes=1)

        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec /= norm
        return vec

    def encode(self, texts: Sequence[str], batch_size: int = 128) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._embed_one(t) for t in texts]).astype(np.float32)

    def encode_one(self, text: str) -> np.ndarray:
        return self._embed_one(text)
