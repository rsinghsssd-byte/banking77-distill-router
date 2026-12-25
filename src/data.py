"""Stage 0: Download PolyAI/banking77, compute token length EDA, and create leak-free splits."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from datasets import load_dataset
from sklearn.model_selection import StratifiedShuffleSplit
from transformers import AutoTokenizer

from src.utils import load_config, load_json, save_json, set_seed, setup_logging

logger = setup_logging("data")


def load_banking77_dataset(dataset_name: str):
    """Load PolyAI/banking77 via HF datasets, handling legacy script fallback."""
    try:
        ds = load_dataset(dataset_name)
    except (RuntimeError, ValueError) as exc:
        logger.warning(
            "Standard load_dataset failed (%s); retrying with revision='refs/convert/parquet'.",
            exc,
        )
        ds = load_dataset(dataset_name, revision="refs/convert/parquet")

    label_names = list(ds["train"].features["label"].names)
    assert len(ds["train"]) == 10003, f"Expected 10003 train rows, got {len(ds['train'])}"
    assert len(ds["test"]) == 3080, f"Expected 3080 test rows, got {len(ds['test'])}"
    assert len(label_names) == 77, f"Expected 77 classes, got {len(label_names)}"
    return ds, label_names


def _write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_split(splits_dir: str | Path, split_name: str) -> list[dict[str, Any]]:
    """Load a persisted JSONL split ('train_inner', 'val', or 'test')."""
    path = Path(splits_dir) / f"{split_name}.jsonl"
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_label_map(splits_dir: str | Path) -> dict[str, Any]:
    """Load persisted label_map.json with id2label, label2id, num_labels, and urgent_intents."""
    return load_json(Path(splits_dir) / "label_map.json")


def get_effective_max_length(cfg: dict[str, Any]) -> int:
    """Return effective_max_length from eda_stats.json if present, else config default."""
    eda_path = Path(cfg["paths"]["splits_dir"]) / "eda_stats.json"
    if eda_path.exists():
        stats = load_json(eda_path)
        return int(stats["effective_max_length"])
    return int(cfg["dataset"]["max_length"])


def _plot_token_lengths(
    lengths: np.ndarray,
    p95: float,
    p99: float,
    effective_max_len: int,
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=150)
    bins = np.arange(0, int(lengths.max()) + 4, 2)
    ax.hist(lengths, bins=bins, color="#2563eb", alpha=0.82, edgecolor="white", linewidth=0.4)
    ax.axvline(p95, color="#f59e0b", linestyle="--", linewidth=1.8, label=f"p95 = {p95:.1f}")
    ax.axvline(p99, color="#ef4444", linestyle="--", linewidth=1.8, label=f"p99 = {p99:.1f}")
    ax.axvline(
        effective_max_len,
        color="#10b981",
        linestyle="-",
        linewidth=2.0,
        label=f"max_length = {effective_max_len}",
    )
    ax.set_title("Banking77 Training Set Token Length Distribution (bert-base-uncased)")
    ax.set_xlabel("Token Length (including [CLS] / [SEP])")
    ax.set_ylabel("Number of Queries")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def prepare_data(config_path: str | Path = "configs/base.yaml") -> dict[str, Any]:
    """Run Stage 0 end-to-end: load dataset, EDA, stratified split, persist artifacts."""
    cfg = load_config(config_path)
    seed = int(cfg["seed"])
    set_seed(seed)

    splits_dir = Path(cfg["paths"]["splits_dir"])
    reports_dir = Path(cfg["paths"]["reports_dir"])
    splits_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading dataset '%s'...", cfg["dataset"]["name"])
    ds, label_names = load_banking77_dataset(cfg["dataset"]["name"])

    id2label = {str(i): name for i, name in enumerate(label_names)}
    label2id = {name: i for i, name in enumerate(label_names)}

    urgent_intents = list(cfg["urgent_intents"])
    missing_urgent = [name for name in urgent_intents if name not in label2id]
    if missing_urgent:
        raise ValueError(f"Urgent intents not found in dataset labels: {missing_urgent}")

    # Token length EDA on official train split only (never touch test for config decisions)
    tokenizer_name = cfg["teacher"]["model_name"]
    logger.info("Running token length EDA with tokenizer '%s'...", tokenizer_name)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    train_texts = list(ds["train"]["text"])
    train_labels = np.array(ds["train"]["label"], dtype=np.int64)

    encoded = tokenizer(train_texts, add_special_tokens=True, truncation=False)
    lengths = np.array([len(ids) for ids in encoded["input_ids"]], dtype=np.int32)

    p50, p90, p95, p99 = np.percentile(lengths, [50, 90, 95, 99])
    base_max_len = int(cfg["dataset"]["max_length"])
    fallback_max_len = int(cfg["dataset"]["fallback_max_length"])
    effective_max_len = fallback_max_len if p99 > base_max_len else base_max_len

    logger.info(
        "Token lengths: min=%d, mean=%.1f, p50=%.1f, p90=%.1f, p95=%.1f, p99=%.1f, max=%d | "
        "<=64: %.2f%% | <=96: %.2f%% | effective_max_length=%d",
        int(lengths.min()),
        float(lengths.mean()),
        float(p50),
        float(p90),
        float(p95),
        float(p99),
        int(lengths.max()),
        float(100.0 * (lengths <= 64).mean()),
        float(100.0 * (lengths <= 96).mean()),
        effective_max_len,
    )

    _plot_token_lengths(
        lengths=lengths,
        p95=float(p95),
        p99=float(p99),
        effective_max_len=effective_max_len,
        out_path=reports_dir / "token_length_distribution.png",
    )

    # Deterministic stratified 85% / 15% split of official train
    val_size = float(cfg["dataset"]["val_size"])
    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
    train_inner_idx, val_idx = next(sss.split(np.zeros(len(train_labels)), train_labels))
    train_inner_idx = np.sort(train_inner_idx).tolist()
    val_idx = np.sort(val_idx).tolist()
    test_idx = list(range(len(ds["test"])))

    train_inner_rows = [
        {"row_id": int(i), "text": ds["train"][int(i)]["text"], "label": int(train_labels[i])}
        for i in train_inner_idx
    ]
    val_rows = [
        {"row_id": int(i), "text": ds["train"][int(i)]["text"], "label": int(train_labels[i])}
        for i in val_idx
    ]
    test_rows = [
        {
            "row_id": int(i),
            "text": ds["test"][int(i)]["text"],
            "label": int(ds["test"][int(i)]["label"]),
        }
        for i in test_idx
    ]

    _write_jsonl(train_inner_rows, splits_dir / "train_inner.jsonl")
    _write_jsonl(val_rows, splits_dir / "val.jsonl")
    _write_jsonl(test_rows, splits_dir / "test.jsonl")

    split_indices = {
        "seed": seed,
        "val_size": val_size,
        "train_inner_indices": train_inner_idx,
        "val_indices": val_idx,
        "test_indices": test_idx,
    }
    save_json(split_indices, splits_dir / "split_indices.json")

    label_map = {
        "num_labels": len(label_names),
        "id2label": id2label,
        "label2id": label2id,
        "urgent_intents": urgent_intents,
    }
    save_json(label_map, splits_dir / "label_map.json")

    ti_counts = Counter(r["label"] for r in train_inner_rows)
    val_counts = Counter(r["label"] for r in val_rows)
    test_counts = Counter(r["label"] for r in test_rows)

    eda_stats = {
        "dataset_name": cfg["dataset"]["name"],
        "seed": seed,
        "num_labels": len(label_names),
        "splits": {
            "train_inner": {
                "count": len(train_inner_rows),
                "num_classes": len(ti_counts),
                "min_per_class": int(min(ti_counts.values())),
                "max_per_class": int(max(ti_counts.values())),
            },
            "val": {
                "count": len(val_rows),
                "num_classes": len(val_counts),
                "min_per_class": int(min(val_counts.values())),
                "max_per_class": int(max(val_counts.values())),
            },
            "test": {
                "count": len(test_rows),
                "num_classes": len(test_counts),
                "min_per_class": int(min(test_counts.values())),
                "max_per_class": int(max(test_counts.values())),
            },
        },
        "token_lengths_train": {
            "tokenizer": tokenizer_name,
            "min": int(lengths.min()),
            "mean": round(float(lengths.mean()), 2),
            "p50": float(p50),
            "p90": float(p90),
            "p95": float(p95),
            "p99": float(p99),
            "max": int(lengths.max()),
            "frac_le_64": round(float((lengths <= 64).mean()), 6),
            "frac_le_96": round(float((lengths <= 96).mean()), 6),
        },
        "effective_max_length": effective_max_len,
    }
    save_json(eda_stats, splits_dir / "eda_stats.json")
    logger.info(
        "Persisted splits to '%s' (train_inner=%d, val=%d, test=%d).",
        splits_dir,
        len(train_inner_rows),
        len(val_rows),
        len(test_rows),
    )
    return eda_stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 0: Banking77 data prep & EDA.")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    args = parser.parse_args()
    prepare_data(args.config)


if __name__ == "__main__":
    main()
