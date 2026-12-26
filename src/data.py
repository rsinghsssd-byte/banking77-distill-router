"""Stage 0: Download PolyAI/banking77, run token-length EDA, and write leak-free splits."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from datasets import load_dataset
from sklearn.model_selection import StratifiedShuffleSplit
from transformers import AutoTokenizer

from src.plotting import plot_token_lengths
from src.utils import get_logger, load_config, read_json, set_seed, write_json

log = get_logger("data")


def load_banking77(dataset_name: str):
    try:
        ds = load_dataset(dataset_name)
    except (RuntimeError, ValueError) as exc:
        log.warning("standard load failed (%s); retrying parquet revision", exc)
        ds = load_dataset(dataset_name, revision="refs/convert/parquet")

    labels = list(ds["train"].features["label"].names)
    if len(ds["train"]) != 10003 or len(ds["test"]) != 3080 or len(labels) != 77:
        raise ValueError(
            f"unexpected dataset shape: train={len(ds['train'])} "
            f"test={len(ds['test'])} classes={len(labels)}"
        )
    return ds, labels


def _write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_split(splits_dir: str | Path, split_name: str) -> list[dict[str, Any]]:
    path = Path(splits_dir) / f"{split_name}.jsonl"
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_label_map(splits_dir: str | Path) -> dict[str, Any]:
    return read_json(Path(splits_dir) / "label_map.json")


def get_max_length(cfg: dict[str, Any]) -> int:
    eda_path = Path(cfg["paths"]["splits_dir"]) / "eda_stats.json"
    if eda_path.exists():
        return int(read_json(eda_path)["effective_max_length"])
    return int(cfg["dataset"]["max_length"])


def _split_summary(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(r["label"] for r in rows)
    return {
        "count": len(rows),
        "num_classes": len(counts),
        "min_per_class": int(min(counts.values())),
        "max_per_class": int(max(counts.values())),
    }


def prepare_data(config_path: str | Path = "configs/base.yaml") -> dict[str, Any]:
    cfg = load_config(config_path)
    seed = int(cfg["seed"])
    set_seed(seed)

    splits_dir = Path(cfg["paths"]["splits_dir"])
    reports_dir = Path(cfg["paths"]["reports_dir"])
    splits_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    ds, label_names = load_banking77(cfg["dataset"]["name"])
    id2label = {str(i): name for i, name in enumerate(label_names)}
    label2id = {name: i for i, name in enumerate(label_names)}

    urgent_intents = list(cfg["urgent_intents"])
    missing = [name for name in urgent_intents if name not in label2id]
    if missing:
        raise ValueError(f"unknown urgent intents: {missing}")

    # Run length EDA on train only so test never informs max_length.
    tok_name = cfg["teacher"]["model_name"]
    tokenizer = AutoTokenizer.from_pretrained(tok_name)
    train_labels = np.array(ds["train"]["label"], dtype=np.int64)
    encoded = tokenizer(list(ds["train"]["text"]), add_special_tokens=True, truncation=False)
    lengths = np.array([len(ids) for ids in encoded["input_ids"]], dtype=np.int32)

    p50, p90, p95, p99 = np.percentile(lengths, [50, 90, 95, 99])
    max_len = (
        int(cfg["dataset"]["fallback_max_length"])
        if p99 > int(cfg["dataset"]["max_length"])
        else int(cfg["dataset"]["max_length"])
    )
    plot_token_lengths(
        lengths, float(p95), float(p99), max_len, reports_dir / "token_length_distribution.png"
    )
    log.info(
        "tokens min=%d mean=%.1f p50=%.0f p95=%.0f p99=%.0f max=%d <=64=%.2f%% max_len=%d",
        int(lengths.min()),
        float(lengths.mean()),
        float(p50),
        float(p95),
        float(p99),
        int(lengths.max()),
        float(100.0 * (lengths <= 64).mean()),
        max_len,
    )

    val_size = float(cfg["dataset"]["val_size"])
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
    ti_idx, val_idx = next(splitter.split(np.zeros(len(train_labels)), train_labels))
    ti_idx = np.sort(ti_idx).tolist()
    val_idx = np.sort(val_idx).tolist()
    test_idx = list(range(len(ds["test"])))

    train_inner = [
        {"row_id": i, "text": ds["train"][i]["text"], "label": int(train_labels[i])} for i in ti_idx
    ]
    val_rows = [
        {"row_id": i, "text": ds["train"][i]["text"], "label": int(train_labels[i])}
        for i in val_idx
    ]
    test_rows = [
        {"row_id": i, "text": ds["test"][i]["text"], "label": int(ds["test"][i]["label"])}
        for i in test_idx
    ]

    _write_jsonl(train_inner, splits_dir / "train_inner.jsonl")
    _write_jsonl(val_rows, splits_dir / "val.jsonl")
    _write_jsonl(test_rows, splits_dir / "test.jsonl")

    write_json(
        {
            "seed": seed,
            "val_size": val_size,
            "train_inner_indices": ti_idx,
            "val_indices": val_idx,
            "test_indices": test_idx,
        },
        splits_dir / "split_indices.json",
    )
    write_json(
        {
            "num_labels": len(label_names),
            "id2label": id2label,
            "label2id": label2id,
            "urgent_intents": urgent_intents,
        },
        splits_dir / "label_map.json",
    )

    stats = {
        "dataset_name": cfg["dataset"]["name"],
        "seed": seed,
        "num_labels": len(label_names),
        "splits": {
            "train_inner": _split_summary(train_inner),
            "val": _split_summary(val_rows),
            "test": _split_summary(test_rows),
        },
        "token_lengths_train": {
            "tokenizer": tok_name,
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
        "effective_max_length": max_len,
    }
    write_json(stats, splits_dir / "eda_stats.json")
    log.info(
        "wrote splits: train_inner=%d val=%d test=%d",
        len(train_inner),
        len(val_rows),
        len(test_rows),
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 0: Banking77 data prep and EDA.")
    parser.add_argument("--config", default="configs/base.yaml")
    prepare_data(parser.parse_args().config)


if __name__ == "__main__":
    main()
