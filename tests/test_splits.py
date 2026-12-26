"""Integrity tests for leak-free splits and cached teacher logit alignment."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from src.data import load_label_map, load_split
from src.utils import load_config, read_json

CFG = load_config("configs/base.yaml")
SPLITS_DIR = Path(CFG["paths"]["splits_dir"])
LOGITS_DIR = Path(CFG["paths"]["teacher_logits_dir"])


def test_splits_disjoint_and_exact_sizes() -> None:
    if not (SPLITS_DIR / "split_indices.json").exists():
        pytest.skip("splits not generated yet")

    indices = read_json(SPLITS_DIR / "split_indices.json")
    ti = set(indices["train_inner_indices"])
    val = set(indices["val_indices"])
    test = indices["test_indices"]

    assert len(ti) == 8502
    assert len(val) == 1501
    assert len(ti | val) == 10003
    assert ti.isdisjoint(val)
    assert len(test) == 3080
    assert len(set(test)) == 3080

    train_rows = load_split(SPLITS_DIR, "train_inner")
    val_rows = load_split(SPLITS_DIR, "val")
    assert len(train_rows) == 8502
    assert len(val_rows) == 1501
    assert len(load_split(SPLITS_DIR, "test")) == 3080
    assert {r["row_id"] for r in train_rows}.isdisjoint(r["row_id"] for r in val_rows)


def test_all_77_classes_present() -> None:
    if not (SPLITS_DIR / "train_inner.jsonl").exists():
        pytest.skip("splits not generated yet")

    for split_name in ("train_inner", "val", "test"):
        counts = Counter(r["label"] for r in load_split(SPLITS_DIR, split_name))
        assert len(counts) == 77
        assert min(counts.values()) > 0


def test_label_map_bijection_and_urgent_intents() -> None:
    if not (SPLITS_DIR / "label_map.json").exists():
        pytest.skip("label_map.json not generated yet")

    lm = load_label_map(SPLITS_DIR)
    id2label = {int(k): v for k, v in lm["id2label"].items()}
    label2id = {k: int(v) for k, v in lm["label2id"].items()}

    assert lm["num_labels"] == 77
    assert len(id2label) == 77 and len(label2id) == 77
    assert all(label2id[name] == idx for idx, name in id2label.items())
    assert all(intent in label2id for intent in lm["urgent_intents"])


def test_teacher_logits_alignment_and_validity() -> None:
    if not (LOGITS_DIR / "train_inner_logits.npy").exists():
        pytest.skip("teacher logits not cached yet")

    for split_name, expected_n in (("train_inner", 8502), ("val", 1501)):
        expected_ids = np.array(
            [int(r["row_id"]) for r in load_split(SPLITS_DIR, split_name)], dtype=np.int64
        )
        logits = np.load(LOGITS_DIR / f"{split_name}_logits.npy")
        row_ids = np.load(LOGITS_DIR / f"{split_name}_row_ids.npy")

        assert logits.shape == (expected_n, 77)
        assert logits.dtype == np.float32
        assert np.isfinite(logits).all()
        assert np.array_equal(row_ids, expected_ids)
