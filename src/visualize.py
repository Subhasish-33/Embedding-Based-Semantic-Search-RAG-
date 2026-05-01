"""
Visualization Module.

Generates comparison bar charts and per-query plots for
BM25 vs Semantic Search evaluation results.
"""

import os
import logging
from typing import Dict

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np

from src.config import PLOTS_DIR

logger = logging.getLogger(__name__)

# ─── Style Configuration ────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor": "#161b22",
    "axes.edgecolor": "#30363d",
    "axes.labelcolor": "#c9d1d9",
    "text.color": "#c9d1d9",
    "xtick.color": "#8b949e",
    "ytick.color": "#8b949e",
    "grid.color": "#21262d",
    "font.family": "sans-serif",
    "font.size": 12,
})

SEMANTIC_COLOR = "#58a6ff"
BM25_COLOR = "#f78166"
ACCENT_GREEN = "#3fb950"


def plot_comparison(results: Dict, save_path: str = None) -> str:
    """
    Generate a grouped bar chart comparing BM25 vs Semantic Search.

    Args:
        results: Evaluation results dict from evaluate.run_evaluation()
        save_path: Optional custom save path.

    Returns:
        Path to the saved plot.
    """
    if save_path is None:
        save_path = os.path.join(PLOTS_DIR, "relevance_comparison.png")

    summary = results["summary"]

    metrics = ["Precision@5", "MRR"]
    semantic_scores = [summary["semantic_avg_p_at_k"], summary["semantic_avg_mrr"]]
    bm25_scores = [summary["bm25_avg_p_at_k"], summary["bm25_avg_mrr"]]

    x = np.arange(len(metrics))
    width = 0.3

    fig, ax = plt.subplots(figsize=(10, 6))

    bars_bm25 = ax.bar(x - width / 2, bm25_scores, width, label="BM25 (Keyword)",
                       color=BM25_COLOR, edgecolor="#0d1117", linewidth=1.5,
                       zorder=3, alpha=0.9)
    bars_sem = ax.bar(x + width / 2, semantic_scores, width, label="Semantic Search",
                      color=SEMANTIC_COLOR, edgecolor="#0d1117", linewidth=1.5,
                      zorder=3, alpha=0.9)

    # Value labels on bars
    for bar in bars_bm25:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{bar.get_height():.3f}", ha="center", va="bottom",
                fontweight="bold", fontsize=13, color=BM25_COLOR)
    for bar in bars_sem:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{bar.get_height():.3f}", ha="center", va="bottom",
                fontweight="bold", fontsize=13, color=SEMANTIC_COLOR)

    ax.set_ylabel("Score", fontsize=14, fontweight="bold")
    ax.set_title("BM25 vs Semantic Search — Relevance Comparison",
                 fontsize=16, fontweight="bold", pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=13)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=12, loc="upper left", framealpha=0.8)
    ax.grid(axis="y", alpha=0.3, zorder=0)

    # Improvement annotation
    p_imp = summary.get("p_at_k_improvement_pct", 0)
    ax.annotate(
        f"+{p_imp:.1f}% improvement",
        xy=(0 + width / 2, summary["semantic_avg_p_at_k"]),
        xytext=(0.6, summary["semantic_avg_p_at_k"] + 0.12),
        arrowprops=dict(arrowstyle="->", color=ACCENT_GREEN, lw=2),
        fontsize=12, fontweight="bold", color=ACCENT_GREEN,
    )

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    logger.info(f"Comparison plot saved to {save_path}")
    return save_path


def plot_per_query(results: Dict, save_path: str = None) -> str:
    """
    Generate a per-query comparison chart.

    Args:
        results: Evaluation results dict.
        save_path: Optional custom save path.

    Returns:
        Path to the saved plot.
    """
    if save_path is None:
        save_path = os.path.join(PLOTS_DIR, "per_query_comparison.png")

    queries_data = results["queries"]
    n = len(queries_data)

    # Shorten query labels
    labels = [q["query"][:25] + "..." if len(q["query"]) > 25 else q["query"]
              for q in queries_data]
    sem_p = [q["semantic_p_at_k"] for q in queries_data]
    bm25_p = [q["bm25_p_at_k"] for q in queries_data]

    fig, ax = plt.subplots(figsize=(14, 8))

    x = np.arange(n)
    width = 0.35

    ax.barh(x - width / 2, bm25_p, width, label="BM25", color=BM25_COLOR, alpha=0.85)
    ax.barh(x + width / 2, sem_p, width, label="Semantic", color=SEMANTIC_COLOR, alpha=0.85)

    ax.set_xlabel("Precision@5", fontsize=13, fontweight="bold")
    ax.set_title("Per-Query Precision@5 — BM25 vs Semantic Search",
                 fontsize=15, fontweight="bold", pad=15)
    ax.set_yticks(x)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlim(0, 1.05)
    ax.legend(fontsize=11, loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    ax.invert_yaxis()

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    logger.info(f"Per-query plot saved to {save_path}")
    return save_path
