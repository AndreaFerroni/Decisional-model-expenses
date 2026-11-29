"""CLI entrypoint for `expense-categorizer`."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .encoders import MockBiEncoder, ONNXBiEncoder
from .engine import OnDeviceDualScopeCategorizer
from .parsers import ParsedTransaction, parse_statement
from .preprocessing import detect_internal_liquidity, format_transaction_input
from .taxonomy import ALL_MICROS, MICRO_TO_MACRO, TAXONOMY, get_macro_label, get_micro_label


def _cmd_predict(args: argparse.Namespace) -> int:
    cat = OnDeviceDualScopeCategorizer.from_onnx_dir(
        args.onnx_dir,
        user_mode=args.mode,
        lang=args.lang,
        db_path=args.db_path,
    )
    try:
        res = cat.categorize(args.text, amount=args.amount, direction=args.direction)
        payload = {
            "input": format_transaction_input(args.text, amount=args.amount, direction=args.direction),
            "status": res.status,
            "assigned_category": res.assigned_category,
            "display_category": res.display_category,
            "display_label": res.display_label,
            "micro_category": res.micro_category,
            "macro_category": res.macro_category,
            "confidence": round(res.confidence, 4),
            "margin": round(res.margin, 4),
            "source": res.source,
            "merchant_key": res.merchant_key,
            "suggested_category": res.suggested_category,
            "top_k_candidates": [(c, round(s, 4)) for c, s in res.top_k_candidates],
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    finally:
        cat.close()


def _cmd_classify(args: argparse.Namespace) -> int:
    rows = parse_statement(args.input)
    cat = OnDeviceDualScopeCategorizer.from_onnx_dir(
        args.onnx_dir,
        user_mode=args.mode,
        lang=args.lang,
        db_path=args.db_path,
    )
    try:
        filtered: List[tuple[ParsedTransaction, str]] = []
        active: List[ParsedTransaction] = []

        for tx in rows:
            if tx.state and tx.state not in ("COMPLETATO", "COMPLETED"):
                filtered.append((tx, f"NON_COMPLETED({tx.state})"))
                continue
            liq = detect_internal_liquidity(
                desc=tx.description,
                tipo=tx.tx_type,
                prodotto=tx.product,
                owner_name=args.owner_name,
            )
            if liq is not None:
                filtered.append((tx, liq))
                continue
            active.append(tx)

        t0 = time.perf_counter()
        batch_inputs = [(tx.description, tx.amount, tx.direction) for tx in active]
        results = cat.categorize_batch(batch_inputs)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        expenses = [(tx, res) for tx, res in zip(active, results) if tx.direction == "OUT"]
        incomes = [(tx, res) for tx, res in zip(active, results) if tx.direction == "IN"]
        total_out = sum(tx.amount for tx, _ in expenses)
        total_in = sum(tx.amount for tx, _ in incomes)

        macro_totals: Dict[str, float] = defaultdict(float)
        macro_counts: Dict[str, int] = defaultdict(int)
        for tx, res in expenses:
            m = res.macro_category or "uncategorized"
            macro_totals[m] += tx.amount
            macro_counts[m] += 1

        print("=" * 84)
        print(f"EXPENSE CATEGORIZER v1.0 — STATEMENT SUMMARY ({args.input.name})")
        print("=" * 84)
        print(f"Total parsed rows        : {len(rows)}")
        print(f"Filtered (internal/void) : {len(filtered)}")
        print(f"Expenses classified      : {len(expenses)} -> {total_out:,.2f} EUR")
        print(f"Incomes classified       : {len(incomes)} -> {total_in:,.2f} EUR")
        print(f"ONNX INT8 inference time : {elapsed_ms:.1f} ms ({len(active) / max(elapsed_ms / 1000.0, 1e-6):.0f} tx/s)")
        print("=" * 84)

        print("\nSPENDING BY MACRO-CATEGORY:")
        print("-" * 74)
        for m_id, m_amt in sorted(macro_totals.items(), key=lambda kv: -kv[1]):
            lbl = get_macro_label(m_id, args.lang) if m_id != "uncategorized" else "Uncategorized / HITL"
            pct = (m_amt / total_out * 100.0) if total_out > 0 else 0.0
            print(f"{lbl[:34]:<34} | {m_amt:>9.2f} EUR | {pct:>5.1f}% | {macro_counts[m_id]:>4} tx")
        print("-" * 74)

        print(f"\nSAMPLE CLASSIFICATIONS (first {min(20, len(active))}):")
        print("-" * 96)
        for tx, res in list(zip(active, results))[:20]:
            lbl = res.display_label or (f"HITL?({res.top_k_candidates[0][0]})" if res.top_k_candidates else "HITL")
            sign = "+" if tx.direction == "IN" else "-"
            print(
                f"{tx.description[:32]:<32} | {sign}{tx.amount:>8.2f} | "
                f"{lbl[:30]:<30} | {res.confidence:.3f} | {res.status}"
            )

        if args.output_json is not None:
            out_records = [
                {
                    "date": tx.date,
                    "description": tx.description,
                    "amount": tx.amount,
                    "direction": tx.direction,
                    "status": res.status,
                    "assigned_category": res.assigned_category,
                    "macro_category": res.macro_category,
                    "display_label": res.display_label,
                    "confidence": round(res.confidence, 4),
                    "source": res.source,
                }
                for tx, res in zip(active, results)
            ]
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json.dumps(out_records, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"\nSaved JSON report -> {args.output_json}")
        return 0
    finally:
        cat.close()


def _cmd_compare(args: argparse.Namespace) -> int:
    rows = parse_statement(args.input)
    active = [
        tx
        for tx in rows
        if (not tx.state or tx.state in ("COMPLETATO", "COMPLETED"))
        and detect_internal_liquidity(tx.description, tx.tx_type, tx.product, args.owner_name) is None
    ]
    texts = [format_transaction_input(tx.description, tx.amount, tx.direction) for tx in active]

    onnx_enc = ONNXBiEncoder(args.onnx_dir)
    meta = json.loads((args.onnx_dir / "taxonomy_embeddings.json").read_text(encoding="utf-8"))
    onnx_proto = np.array([meta["category_embeddings"][m] for m in ALL_MICROS], dtype=np.float32)
    onnx_proto /= np.clip(np.linalg.norm(onnx_proto, axis=1, keepdims=True), 1e-12, None)

    t0 = time.perf_counter()
    onnx_vecs = onnx_enc.encode(texts)
    onnx_sims = onnx_vecs @ onnx_proto.T
    onnx_ms = (time.perf_counter() - t0) * 1000.0

    mock_enc = MockBiEncoder(dim=384)
    mock_proto = mock_enc.encode([TAXONOMY[m] for m in ALL_MICROS])
    t1 = time.perf_counter()
    mock_vecs = mock_enc.encode(texts)
    mock_sims = mock_vecs @ mock_proto.T
    mock_ms = (time.perf_counter() - t1) * 1000.0

    print("=" * 104)
    print(f"ONNX INT8 (Trained) vs Mock Feature-Hashing Baseline ({len(active)} active transactions)")
    print("=" * 104)
    for idx in range(min(15, len(active))):
        o_i = int(np.argmax(onnx_sims[idx]))
        m_i = int(np.argmax(mock_sims[idx]))
        o_lbl = f"{get_micro_label(ALL_MICROS[o_i], args.lang)[:24]} ({onnx_sims[idx, o_i]:.2f})"
        m_lbl = f"{get_micro_label(ALL_MICROS[m_i], args.lang)[:24]} ({mock_sims[idx, m_i]:.2f})"
        print(f"{active[idx].description[:32]:<32} | ONNX: {o_lbl:<32} | Mock: {m_lbl}")

    print("-" * 104)
    print(f"ONNX INT8 time: {onnx_ms:.1f} ms | mean top1 cosine: {float(np.mean(np.max(onnx_sims, axis=1))):.3f}")
    print(f"Mock time     : {mock_ms:.1f} ms | mean top1 cosine: {float(np.mean(np.max(mock_sims, axis=1))):.3f}")
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    test_rows = [json.loads(line) for line in args.test_file.open(encoding="utf-8") if line.strip()]
    if args.max_samples and args.max_samples > 0:
        test_rows = test_rows[: args.max_samples]

    enc = ONNXBiEncoder(args.onnx_dir)
    meta = json.loads((args.onnx_dir / "taxonomy_embeddings.json").read_text(encoding="utf-8"))
    proto = np.array([meta["category_embeddings"][m] for m in ALL_MICROS], dtype=np.float32)
    proto /= np.clip(np.linalg.norm(proto, axis=1, keepdims=True), 1e-12, None)

    t0 = time.perf_counter()
    vecs = enc.encode([r["text"] for r in test_rows], batch_size=128)
    sims = vecs @ proto.T
    elapsed = time.perf_counter() - t0

    preds = np.argmax(sims, axis=1)
    top1 = np.mean([ALL_MICROS[int(p)] == r["micro_category"] for p, r in zip(preds, test_rows)])
    macro1 = np.mean([MICRO_TO_MACRO[ALL_MICROS[int(p)]] == r["macro_category"] for p, r in zip(preds, test_rows)])
    print(
        f"Benchmark ({len(test_rows)} rows in {elapsed:.2f}s -> {len(test_rows)/elapsed:.1f} tx/s): "
        f"Micro Top-1={top1*100:.2f}% | Macro Top-1={macro1*100:.2f}%"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="expense-categorizer",
        description="On-device banking transaction categorizer (ONNX INT8 Dual-Scope + SQLite Continual Learning).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_pred = sub.add_parser("predict", help="Categorize a single transaction description.")
    p_pred.add_argument("text", help="Raw transaction description.")
    p_pred.add_argument("--amount", type=float, default=None)
    p_pred.add_argument("--direction", choices=["IN", "OUT"], default=None)
    p_pred.add_argument("--onnx-dir", type=Path, default=Path("artifacts/onnx_int8"))
    p_pred.add_argument("--db-path", default=":memory:")
    p_pred.add_argument("--mode", choices=["analytical", "minimalist"], default="analytical")
    p_pred.add_argument("--lang", choices=["it", "en"], default="it")

    p_cls = sub.add_parser("classify", help="Classify a bank statement TSV/CSV file.")
    p_cls.add_argument("--input", type=Path, required=True)
    p_cls.add_argument("--owner-name", default="")
    p_cls.add_argument("--onnx-dir", type=Path, default=Path("artifacts/onnx_int8"))
    p_cls.add_argument("--db-path", default=":memory:")
    p_cls.add_argument("--mode", choices=["analytical", "minimalist"], default="analytical")
    p_cls.add_argument("--lang", choices=["it", "en"], default="it")
    p_cls.add_argument("--output-json", type=Path, default=None)

    p_cmp = sub.add_parser("compare", help="Compare trained ONNX INT8 model vs Mock baseline on a statement.")
    p_cmp.add_argument("--input", type=Path, default=Path("data/sample_statement.tsv"))
    p_cmp.add_argument("--owner-name", default="")
    p_cmp.add_argument("--onnx-dir", type=Path, default=Path("artifacts/onnx_int8"))
    p_cmp.add_argument("--lang", choices=["it", "en"], default="it")

    p_bmk = sub.add_parser("benchmark", help="Evaluate ONNX INT8 model on a JSONL test dataset.")
    p_bmk.add_argument("--test-file", type=Path, default=Path("data/test_dataset.jsonl"))
    p_bmk.add_argument("--onnx-dir", type=Path, default=Path("artifacts/onnx_int8"))
    p_bmk.add_argument("--max-samples", type=int, default=0)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "predict":
        return _cmd_predict(args)
    if args.command == "classify":
        return _cmd_classify(args)
    if args.command == "compare":
        return _cmd_compare(args)
    if args.command == "benchmark":
        return _cmd_benchmark(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
