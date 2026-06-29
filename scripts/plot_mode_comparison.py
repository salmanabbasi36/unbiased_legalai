#!/usr/bin/env python3
"""
Comparative visualization for courtroom ablation modes.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

MODE_ORDER = ["zero_shot", "rag_only", "agents_no_rag", "full"]
MODE_LABELS = {
    "zero_shot": "Zero-shot",
    "rag_only": "RAG-only",
    "agents_no_rag": "Agents/no-RAG",
    "full": "Full (RAG+Agents)",
}

METRIC_DIRECTIONS = {
    "macro_f1": +1,
    "micro_f1": +1,
    "citation_precision": +1,
    "citation_recall": +1,
    "consistency_rate": +1,
    "llm_error_rate": -1,
}

CORE_METRICS = ["macro_f1", "micro_f1", "citation_precision", "citation_recall"]


def load_config(config_path: str) -> dict:
    import yaml
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_summary(summary_path: str) -> dict:
    with open(summary_path, "r", encoding="utf-8") as f:
        return json.load(f)


def available_modes(summary: dict):
    return [m for m in MODE_ORDER if isinstance(summary.get(m), dict)]


def minmax_norm(values, direction):
    if not values:
        return []
    vmin, vmax = min(values), max(values)
    if vmax == vmin:
        return [0.5 for _ in values]
    out = [(v - vmin) / (vmax - vmin) for v in values]
    if direction < 0:
        out = [1.0 - x for x in out]
    return out


def compute_composite_scores(summary: dict, modes):
    mode_scores = {m: 0.0 for m in modes}
    used = 0
    for metric, direction in METRIC_DIRECTIONS.items():
        vals = [float(summary[m].get(metric, 0.0) or 0.0) for m in modes]
        if not any(v != 0 for v in vals):
            continue
        normed = minmax_norm(vals, direction)
        for mode, s in zip(modes, normed):
            mode_scores[mode] += s
        used += 1

    if used:
        for m in mode_scores:
            mode_scores[m] = round(mode_scores[m] / used, 4)
    return mode_scores


def ensure_matplotlib():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except Exception as e:
        raise RuntimeError("matplotlib is required. Install with: pip install matplotlib") from e


def plot_core_metrics(plt, summary: dict, modes, out_dir: Path):
    import numpy as np

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.ravel()
    colors = ["#4C78A8", "#F58518", "#54A24B", "#E45756"]

    for i, metric in enumerate(CORE_METRICS):
        ax = axes[i]
        vals = [summary[m].get(metric, 0.0) or 0.0 for m in modes]
        bars = ax.bar(np.arange(len(modes)), vals, color=colors[:len(modes)], alpha=0.9)
        ax.set_title(metric.replace("_", " ").title())
        ax.set_xticks(np.arange(len(modes)))
        ax.set_xticklabels([MODE_LABELS[m] for m in modes], rotation=15, ha="right")
        ax.set_ylim(0, max(vals) * 1.2 if max(vals) > 0 else 1)
        best = int(np.argmax(vals)) if vals else 0
        bars[best].set_edgecolor("black")
        bars[best].set_linewidth(2)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005, f"{v:.3f}", ha="center", va="bottom", fontsize=9)

    fig.suptitle("Mode Comparison: Core Performance Metrics", fontsize=16, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = out_dir / "mode_comparison_core_metrics.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def plot_reliability(plt, summary: dict, modes, out_dir: Path):
    import numpy as np

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(modes))
    width = 0.36
    consistency = [summary[m].get("consistency_rate", 0.0) or 0.0 for m in modes]
    errors = [summary[m].get("llm_error_rate", 0.0) or 0.0 for m in modes]

    b1 = ax.bar(x - width / 2, consistency, width, label="Consistency Rate (higher better)", color="#54A24B")
    b2 = ax.bar(x + width / 2, errors, width, label="LLM Error Rate (lower better)", color="#E45756")

    ax.set_title("Mode Comparison: Reliability")
    ax.set_xticks(x)
    ax.set_xticklabels([MODE_LABELS[m] for m in modes], rotation=15, ha="right")
    ax.legend()
    ax.set_ylim(0, max(max(consistency, default=0), max(errors, default=0)) * 1.25 + 0.01)

    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.005, f"{h:.3f}", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    out = out_dir / "mode_comparison_reliability.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def plot_ranking(plt, scores: dict, out_dir: Path):
    import numpy as np

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    modes = [m for m, _ in ranked]
    vals = [v for _, v in ranked]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(np.arange(len(modes)), vals, color="#4C78A8", alpha=0.92)
    if bars:
        bars[0].set_color("#54A24B")
        bars[0].set_edgecolor("black")
        bars[0].set_linewidth(2)

    ax.set_title("Overall Mode Ranking (Composite Score)")
    ax.set_xticks(np.arange(len(modes)))
    ax.set_xticklabels([MODE_LABELS[m] for m in modes], rotation=15, ha="right")
    ax.set_ylabel("Score (0-1)")
    ax.set_ylim(0, max(vals) * 1.25 if vals else 1)

    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f"{v:.3f}", ha="center", va="bottom")

    if modes:
        ax.text(0.02, 0.95, f"Best mode: {MODE_LABELS[modes[0]]}", transform=ax.transAxes,
                ha="left", va="top", fontsize=11, fontweight="bold")

    fig.tight_layout()
    out = out_dir / "mode_comparison_composite_ranking.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def plot_fairness(plt, summary: dict, out_dir: Path):
    fairness = summary.get("fairness")
    if not isinstance(fairness, dict) or not fairness:
        return None

    labels = ["Prosecution-only", "Defense-only", "Both sides"]
    vals = [
        float(fairness.get("prosecution_only_rate", 0.0) or 0.0),
        float(fairness.get("defense_only_rate", 0.0) or 0.0),
        float(fairness.get("both_sides_rate", 0.0) or 0.0),
    ]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.pie(vals, labels=labels, autopct="%1.1f%%", startangle=120,
           colors=["#E45756", "#72B7B2", "#54A24B"])

    bias = fairness.get("side_balance_bias", None)
    interp = fairness.get("side_balance_interpretation", "")
    ax.set_title(f"Fairness Snapshot\nSide-balance bias: {bias} ({interp})")

    out = out_dir / "fairness_snapshot.png"
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def print_summary(summary: dict, modes, scores: dict):
    print("\n" + "=" * 80)
    print("COMPARATIVE MODE ANALYSIS")
    print("=" * 80)

    for metric, direction in METRIC_DIRECTIONS.items():
        vals = {m: summary[m].get(metric, 0.0) or 0.0 for m in modes}
        best = max(vals, key=vals.get) if direction > 0 else min(vals, key=vals.get)
        arrow = "↑" if direction > 0 else "↓"
        print(f"Best {metric:>18} ({arrow}): {MODE_LABELS[best]:<18} value={vals[best]:.4f}")

    print("-" * 80)
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    for i, (mode, score) in enumerate(ranked, 1):
        print(f"  {i}. {MODE_LABELS[mode]:<18} score={score:.4f}")
    print("=" * 80)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate comparative graphs for all system modes")
    parser.add_argument("--config", default=str(Path(__file__).resolve().parent.parent / "config.yaml"))
    parser.add_argument("--summary", default=None)
    parser.add_argument("--out_dir", default="outputs/mode_visualizations")
    args = parser.parse_args()

    cfg = load_config(args.config)
    summary_path = args.summary or cfg["output"]["eval_summary"]
    if not os.path.isabs(summary_path):
        summary_path = str(Path(__file__).resolve().parent.parent / summary_path)

    summary = load_summary(summary_path)
    modes = available_modes(summary)
    if not modes:
        raise RuntimeError("No mode metrics found in summary JSON")

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = Path(__file__).resolve().parent.parent / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    scores = compute_composite_scores(summary, modes)
    print_summary(summary, modes, scores)

    plt = ensure_matplotlib()
    generated = [
        plot_core_metrics(plt, summary, modes, out_dir),
        plot_reliability(plt, summary, modes, out_dir),
        plot_ranking(plt, scores, out_dir),
    ]
    fair = plot_fairness(plt, summary, out_dir)
    if fair:
        generated.append(fair)

    print("\nGenerated plots:")
    for p in generated:
        print(f"  - {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
