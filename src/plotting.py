"""Matplotlib figures for EDA and locked-test evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODEL_STYLES = {
    "tfidf_logreg": ("TF-IDF + LogReg", "#64748b", "s"),
    "teacher_bert": ("Teacher BERT-base", "#dc2626", "o"),
    "student_hard": ("Student TinyBERT (Hard Labels)", "#f59e0b", "^"),
    "student_distill": ("Student TinyBERT (Distilled)", "#10b981", "*"),
}


def plot_token_lengths(
    lengths: np.ndarray,
    p95: float,
    p99: float,
    max_length: int,
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=150)
    bins = np.arange(0, int(lengths.max()) + 4, 2)
    ax.hist(lengths, bins=bins, color="#2563eb", alpha=0.82, edgecolor="white", linewidth=0.4)
    ax.axvline(p95, color="#f59e0b", linestyle="--", linewidth=1.8, label=f"p95 = {p95:.1f}")
    ax.axvline(p99, color="#ef4444", linestyle="--", linewidth=1.8, label=f"p99 = {p99:.1f}")
    ax.axvline(
        max_length,
        color="#10b981",
        linestyle="-",
        linewidth=2.0,
        label=f"max_length = {max_length}",
    )
    ax.set_title("Banking77 Training Set Token Length Distribution (bert-base-uncased)")
    ax.set_xlabel("Token Length (including [CLS] / [SEP])")
    ax.set_ylabel("Number of Queries")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_pareto(results: dict[str, Any], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.0, 5.4), dpi=150)
    for key, (label, color, marker) in MODEL_STYLES.items():
        if key not in results:
            continue
        m = results[key]
        x, y = m["latency_ms"]["p50_ms"], m["macro_f1"] * 100.0
        size_mb = max(m["disk_size_mb"], 1.0)
        ax.scatter(
            x,
            y,
            s=80 + size_mb * 2.5,
            c=color,
            marker=marker,
            alpha=0.88,
            edgecolors="black",
            linewidths=0.8,
            label=f"{label} ({size_mb:.1f} MB)",
            zorder=4,
        )
        y_offset = -24 if key == "tfidf_logreg" else 12
        ax.annotate(
            f"{y:.2f}%\n{x:.2f} ms",
            (x, y),
            xytext=(0, y_offset),
            textcoords="offset points",
            ha="center",
            fontsize=7.5,
            color="#111827",
        )

    ax.set_xscale("log")
    ax.set_xlabel("Single-Query End-to-End CPU Latency p50 (ms, log scale)")
    ax.set_ylabel("Locked Test Macro-F1 (%)")
    ax.set_title("Banking77 Pareto Frontier: Macro-F1 vs. CPU Latency (bubble size ∝ disk MB)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower left", fontsize=8.0, frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_calibration(results: dict[str, Any], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 6.2), dpi=150)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, alpha=0.7, label="Perfect Calibration")
    for key, (label, color, _) in MODEL_STYLES.items():
        if key not in results:
            continue
        cal = results[key]["calibration"]
        xs = [b["confidence"] for b in cal["bins"] if b["count"] >= 10]
        ys = [b["accuracy"] for b in cal["bins"] if b["count"] >= 10]
        ax.plot(
            xs,
            ys,
            marker="o",
            markersize=4.5,
            linewidth=1.8,
            color=color,
            label=f"{label} (ECE={cal['ece']:.4f})",
        )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_title("Reliability Curves on Locked Banking77 Test Set (15 bins)")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_urgent_recall(
    results: dict[str, Any],
    urgent_intents: list[str],
    out_path: Path,
) -> None:
    present = [(k, lbl, c) for k, (lbl, c, _) in MODEL_STYLES.items() if k in results]
    y = np.arange(len(urgent_intents))
    height = 0.8 / len(present)

    fig, ax = plt.subplots(figsize=(10.5, 7.2), dpi=150)
    for idx, (key, label, color) in enumerate(present):
        recalls = [
            results[key]["urgent_audit"]["per_intent"][name]["recall"] for name in urgent_intents
        ]
        offset = (idx - (len(present) - 1) / 2.0) * height
        ax.barh(y + offset, recalls, height=height * 0.92, label=label, color=color, alpha=0.9)

    ax.set_yticks(y)
    ax.set_yticklabels(urgent_intents, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0.5, 1.02)
    ax.set_xlabel("Recall on Locked Test Set")
    ax.set_title("High-Urgency Financial Intent Recall Audit")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower left", fontsize=8.5, frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
