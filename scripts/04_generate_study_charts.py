#!/usr/bin/env python3
"""Generate all 6 publication-quality PNG charts for `docs/guida_studio/` from real artifacts."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"
DATA_DIR = ROOT / "data"
ASSETS_DIR = ROOT / "docs" / "guida_studio" / "assets"


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 160,
            "savefig.dpi": 160,
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#e2e8f0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
        }
    )


def chart_01_architecture() -> None:
    fig, ax = plt.subplots(figsize=(13, 6.8))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str) -> None:
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=1.0,rounding_size=2.0",
            facecolor=fc, edgecolor=ec, linewidth=1.6
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=10, fontweight="bold", color="#0f172a")
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=8.3, color="#334155")

    def arrow(x1: float, y1: float, x2: float, y2: float, label: str = "", color: str = "#475569") -> None:
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", lw=1.6, color=color, shrinkA=2, shrinkB=2)
        )
        if label:
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            ax.text(mx, my + 2.2, label, ha="center", va="center", fontsize=7.8, fontweight="bold", color=color)

    ax.text(50, 95, "Architettura On-Device Expense Categorizer v1.0 (Zero Cloud / Zero PII)",
            ha="center", va="center", fontsize=13.5, fontweight="bold", color="#0f172a")

    box(3, 68, 21, 16, "1. Input & Parsing", "Revolut / Bank TSV-CSV\n[DIR | BUCKET] + Key Norm", "#eff6ff", "#3b82f6")
    box(29, 68, 21, 16, "2. Filtro Liquidità", "Giroconti / Vault / Top-up\nEsclusi da Spese & Entrate", "#fef3c7", "#d97706")
    box(55, 68, 20, 16, "3. Livello 0 (SQLite)", "Exact Merchant Cache\n(0.01 ms, override immediato)", "#ecfdf5", "#10b981")
    box(79, 68, 18, 16, "4. ONNX INT8", "e5-small Pruned 30k\n32.1 MB | 5.82 ms CPU", "#eef2ff", "#4f46e5")

    arrow(24.5, 76, 28.5, 76)
    arrow(50.5, 76, 54.5, 76, "Attivo")
    arrow(75.5, 76, 78.5, 76, "Miss")

    box(55, 41, 20, 16, "5. Livello 1 (k-NN)", "384D User & Custom\nPrototipi SQLite", "#ecfdf5", "#059669")
    box(79, 41, 18, 16, "6. Dual-Scope", "Cosine 53x384D (6.34 us)\nC_all vs C_user", "#f3e8ff", "#7c3aed")

    arrow(88, 67.5, 88, 57.5, "384D vec")
    arrow(78.5, 49, 75.5, 49, "Check k-NN")

    # 4 Decision states
    box(3, 10, 21, 18, "AUTO_ASSIGN", "score >= 0.35 in C_user\n(o Rollup Minimalist)", "#dcfce7", "#16a34a")
    box(27, 10, 22, 18, "SUGGEST_MISSING", "c*_global not in C_user\n>= 0.45 & margin >= 0.05", "#fef9c3", "#ca8a04")
    box(52, 10, 21, 18, "ASK_USER_HITL", "Incerto / Ambiguo\nTop-k -> Feedback SQLite", "#fee2e2", "#dc2626")
    box(76, 10, 21, 18, "CUSTOM_CATEGORY", "Match Prototipo Custom\n(es. Fotografia Analogica)", "#e0e7ff", "#4338ca")

    arrow(84, 40.5, 13.5, 28.8)
    arrow(86, 40.5, 38.0, 28.8)
    arrow(88, 40.5, 62.5, 28.8)
    arrow(65, 40.5, 86.5, 28.8)

    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "01_architettura_sistema.png", bbox_inches="tight")
    plt.close(fig)


def chart_02_dataset_tiers() -> None:
    train_path = DATA_DIR / "train_dataset.jsonl"
    test_path = DATA_DIR / "test_dataset.jsonl"
    if not train_path.exists() or not test_path.exists():
        print("Skipping 02_diagnosi_dataset_tiers.png: JSONL splits not found in data/ (run scripts/02_generate_dataset.py first).")
        return

    train_regimes: Counter[str] = Counter()
    train_locales: Counter[str] = Counter()
    with train_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            train_regimes[row.get("source_tier", row.get("regime", "unknown"))] += 1
            train_locales[row.get("locale", "IT")] += 1

    test_regimes: Counter[str] = Counter()
    test_locales: Counter[str] = Counter()
    with (DATA_DIR / "test_dataset.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            test_regimes[row.get("regime", "unknown")] += 1
            test_locales[row.get("locale", "IT")] += 1

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    fig.suptitle("Dataset v1.0 (100k righe): Campionamento a 3 Tier & Dual-Regime Split", fontsize=13, fontweight="bold")

    # Left: Train source tiers / regimes
    ax = axes[0]
    labels_l = list(train_regimes.keys())
    vals_l = [train_regimes[k] for k in labels_l]
    colors_l = ["#2563eb", "#0ea5e9", "#14b8a6", "#f59e0b", "#64748b"][: len(labels_l)]
    bars = ax.bar(labels_l, vals_l, color=colors_l, edgecolor="#1e293b", linewidth=0.7)
    ax.set_title("Train Set (80.000 righe) — Distribuzione per Sorgente")
    ax.set_ylabel("Numero transazioni")
    ax.tick_params(axis="x", rotation=18)
    for b, v in zip(bars, vals_l):
        ax.text(b.get_x() + b.get_width() / 2, v + 500, f"{v:,}\n({v/sum(vals_l)*100:.1f}%)", ha="center", va="bottom", fontsize=8.5)
    ax.set_ylim(0, max(vals_l) * 1.22)

    # Right: Test Dual-Regime + Locale split
    ax2 = axes[1]
    t_labels = ["Seen Brands\n(4,999)", "Unseen Entities\n(5,001)", "Locale IT\n(8,000)", "Locale EU\n(2,000)"]
    t_vals = [
        test_regimes.get("seen_brand", 0),
        test_regimes.get("unseen_entity", 0),
        test_locales.get("IT", 0),
        test_locales.get("EU", 0),
    ]
    t_colors = ["#16a34a", "#ea580c", "#3b82f6", "#8b5cf6"]
    bars2 = ax2.bar(t_labels, t_vals, color=t_colors, edgecolor="#1e293b", linewidth=0.7)
    ax2.set_title("Test Set (10.000 righe) — Dual-Regime & Lingua")
    ax2.set_ylabel("Numero transazioni")
    for b, v in zip(bars2, t_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 180, f"{v:,}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.set_ylim(0, max(t_vals) * 1.18)

    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "02_diagnosi_dataset_tiers.png", bbox_inches="tight")
    plt.close(fig)


def chart_03_training_curves(histories: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    fig.suptitle("Torneo Colab Tesla T4 (5 Epoche, Prune-First 30k): Curve di Apprendimento", fontsize=13, fontweight="bold")

    styles = {
        "exp_a_minilm_ce": ("Exp A: MiniLM-L12 + CE", "#2563eb", "o-"),
        "exp_b_minilm_cosface": ("Exp B: MiniLM-L12 + CosFace", "#f59e0b", "s--"),
        "exp_c_e5_small": ("Exp C: e5-small + CE (Champion)", "#16a34a", "D-"),
    }

    for key, (label, color, fmt) in styles.items():
        hist = histories[key]["history"]
        epochs = [h["epoch"] for h in hist]
        val_micro = [h["val_micro_top1"] * 100 for h in hist]
        val_unseen = [h["val_unseen_top1"] * 100 for h in hist]
        axes[0].plot(epochs, val_micro, fmt, label=label, color=color, linewidth=2.0, markersize=6)
        axes[1].plot(epochs, val_unseen, fmt, label=label, color=color, linewidth=2.0, markersize=6)

    axes[0].set_title("Validation Micro Top-1 (53 classi)")
    axes[0].set_xlabel("Epoca")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_xticks([1, 2, 3, 4, 5])
    axes[0].legend(loc="lower right", fontsize=8.5)

    axes[1].set_title("Validation Unseen-Entity Top-1 (Generalizzazione)")
    axes[1].set_xlabel("Epoca")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_xticks([1, 2, 3, 4, 5])
    axes[1].legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "03_torneo_training_curves.png", bbox_inches="tight")
    plt.close(fig)


def chart_04_model_comparison(bench: dict) -> None:
    models = [
        ("v0_beta", "v0 Beta\n(Old MiniLM)", "#94a3b8"),
        ("exp_a_minilm_ce", "Exp A\nMiniLM CE", "#3b82f6"),
        ("exp_b_minilm_cosface", "Exp B\nMiniLM CosFace", "#f59e0b"),
        ("exp_c_e5_small", "Exp C (Winner)\ne5-small CE", "#16a34a"),
    ]
    metrics = [
        ("micro_top1", "10k Micro Top-1"),
        ("seen_brands_micro_top1", "Seen-Brand"),
        ("unseen_entities_micro_top1", "Unseen-Entity"),
        ("eu_micro_top1", "EU Locale"),
        ("macro_avg_f1_53", "Macro-F1 (53)"),
        ("edge_acc", "Edge-Cases (61)"),
    ]

    x = np.arange(len(metrics))
    width = 0.20

    fig, ax = plt.subplots(figsize=(13.5, 5.8))
    for i, (mkey, mlabel, color) in enumerate(models):
        vals = []
        for metric_key, _ in metrics:
            if metric_key == "edge_acc":
                vals.append(bench[mkey]["edge_cases"]["micro_acc"] * 100)
            else:
                vals.append(bench[mkey]["metrics_10k"][metric_key] * 100)
        offset = (i - 1.5) * width
        bars = ax.bar(x + offset, vals, width, label=mlabel.replace("\n", " "), color=color, edgecolor="#1e293b", linewidth=0.6)
        if mkey == "exp_c_e5_small":
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#15803d")

    ax.set_title("Confronto Ablation: v0 Beta vs Torneo Colab (ONNX INT8 su Test Set 10k + Edge-Cases)", fontsize=12.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in metrics], fontsize=9.5)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(50, 106)
    ax.legend(loc="lower right", ncol=2, fontsize=9)

    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "04_confronto_modelli_ablation.png", bbox_inches="tight")
    plt.close(fig)


def chart_05_dual_scope_calibration(bench: dict) -> None:
    c = bench["exp_c_e5_small"]
    tau_rows = c["tau_sweep"]
    ds_rows = [r for r in c["dual_scope_sweep"] if r["margin"] == 0.05]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    fig.suptitle("Calibrazione Soglie Dual-Scope sul Champion (exp_c_e5_small INT8)", fontsize=13, fontweight="bold")

    # Left: tau_high sweep
    taus = [r["tau_high"] for r in tau_rows if r["coverage"] > 0]
    covs = [r["coverage"] * 100 for r in tau_rows if r["coverage"] > 0]
    precs = [r["micro_precision"] * 100 for r in tau_rows if r["coverage"] > 0]
    ax = axes[0]
    ax.plot(taus, covs, "o-", color="#2563eb", linewidth=2, label="Copertura AUTO_ASSIGN (%)")
    ax.plot(taus, precs, "s-", color="#16a34a", linewidth=2, label="Precisione Micro (%)")
    ax.axvline(0.35, color="#dc2626", linestyle="--", linewidth=1.6, label="Soglia Calibrata (0.35)")
    ax.set_title("Trade-off Copertura vs Precisione (auto_threshold)")
    ax.set_xlabel("Soglia Coseno tau_high")
    ax.set_ylabel("Percentuale (%)")
    ax.set_ylim(0, 105)
    ax.legend(loc="center right", fontsize=8.5)

    # Right: dual_scope_sweep (margin=0.05)
    staus = [r["tau_suggest"] for r in ds_rows]
    recalls = [r["recall_of_hidden"] * 100 for r in ds_rows]
    aprecs = [r["alert_precision"] * 100 for r in ds_rows]
    ax2 = axes[1]
    ax2.plot(staus, recalls, "D-", color="#7c3aed", linewidth=2, label="Recall Categorie Nascoste (%)")
    ax2.plot(staus, aprecs, "^-", color="#10b981", linewidth=2, label="Alert Precision (%)")
    ax2.axvline(0.45, color="#dc2626", linestyle="--", linewidth=1.6, label="Soglia Calibrata (0.45, margin=0.05)")
    ax2.set_title("Missing Category Detector (C_all \\ C_user)")
    ax2.set_xlabel("Soglia Coseno tau_suggest")
    ax2.set_ylabel("Percentuale (%)")
    ax2.set_ylim(0, 108)
    ax2.legend(loc="center right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "05_calibrazione_dual_scope.png", bbox_inches="tight")
    plt.close(fig)


def chart_06_per_class_f1(bench: dict) -> None:
    beta_pc = bench["v0_beta"]["per_class"]
    champ_pc = bench["exp_c_e5_small"]["per_class"]
    cats = sorted(champ_pc.keys(), key=lambda k: champ_pc[k]["f1"])

    beta_vals = [beta_pc[k]["f1"] * 100 for k in cats]
    champ_vals = [champ_pc[k]["f1"] * 100 for k in cats]

    y = np.arange(len(cats))
    fig, ax = plt.subplots(figsize=(12, 14.5))
    ax.barh(y - 0.2, beta_vals, height=0.38, color="#94a3b8", label="v0 Beta (Macro-F1: 75.26%)")
    ax.barh(y + 0.2, champ_vals, height=0.38, color="#16a34a", label="Champion exp_c_e5_small (Macro-F1: 89.43%)")

    ax.set_yticks(y)
    ax.set_yticklabels(cats, fontsize=8.2)
    ax.set_xlabel("F1 Score (%)")
    ax.set_xlim(0, 105)
    ax.set_title("F1 per Categoria su tutte le 53 Micro-Categorie: v0 Beta vs Champion v1.0", fontsize=12.5, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)

    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "06_f1_53_categorie_confronto.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    _setup_style()
    bench = json.loads((ARTIFACTS / "benchmark_results.json").read_text(encoding="utf-8"))
    histories = json.loads((ARTIFACTS / "training_histories.json").read_text(encoding="utf-8"))

    chart_01_architecture()
    chart_02_dataset_tiers()
    chart_03_training_curves(histories)
    chart_04_model_comparison(bench)
    chart_05_dual_scope_calibration(bench)
    chart_06_per_class_f1(bench)

    for p in sorted(ASSETS_DIR.glob("*.png")):
        print(f"Generated {p.name}: {p.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
