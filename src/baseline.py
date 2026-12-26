"""Stage 1: TF-IDF (word + char_wb n-grams) + Logistic Regression baseline."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from src.data import load_split
from src.utils import (
    classification_metrics,
    file_size_mb,
    get_logger,
    load_config,
    set_seed,
    summarize_latencies,
    write_json,
)

log = get_logger("baseline")


def build_pipeline(cfg: dict[str, Any], c_value: float, seed: int) -> Pipeline:
    bcfg = cfg["baseline"]
    min_df = int(bcfg["min_df"])
    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=tuple(bcfg["word_ngram_range"]),
                    sublinear_tf=True,
                    min_df=min_df,
                    lowercase=True,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=tuple(bcfg["char_ngram_range"]),
                    sublinear_tf=True,
                    min_df=min_df,
                    lowercase=True,
                ),
            ),
        ]
    )
    clf = LogisticRegression(C=float(c_value), max_iter=int(bcfg["max_iter"]), random_state=seed)
    return Pipeline([("features", features), ("clf", clf)])


def _bench_cpu(model: Pipeline, texts: list[str], warmup: int, runs: int) -> dict[str, float]:
    n = len(texts)
    for i in range(warmup):
        model.predict_proba([texts[i % n]])
    lat = np.empty(runs, dtype=np.float64)
    for i in range(runs):
        t0 = time.perf_counter()
        model.predict_proba([texts[i % n]])
        lat[i] = (time.perf_counter() - t0) * 1000.0
    return summarize_latencies(lat)


def train_baseline(config_path: str | Path = "configs/base.yaml") -> dict[str, Any]:
    cfg = load_config(config_path)
    seed = int(cfg["seed"])
    set_seed(seed)

    splits_dir = Path(cfg["paths"]["splits_dir"])
    out_dir = Path(cfg["paths"]["models_dir"]) / "tfidf_logreg"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = load_split(splits_dir, "train_inner")
    val_rows = load_split(splits_dir, "val")
    x_train = [r["text"] for r in train_rows]
    y_train = np.array([r["label"] for r in train_rows], dtype=np.int64)
    x_val = [r["text"] for r in val_rows]
    y_val = np.array([r["label"] for r in val_rows], dtype=np.int64)

    best_c, best_model, best_metrics = None, None, {"macro_f1": -1.0}
    grid_results: list[dict[str, float]] = []

    for c_val in cfg["baseline"]["c_grid"]:
        pipe = build_pipeline(cfg, float(c_val), seed)
        pipe.fit(x_train, y_train)
        metrics = classification_metrics(y_val, pipe.predict(x_val))
        grid_results.append({"C": float(c_val), **metrics})
        log.info(
            "C=%.1f val_acc=%.4f val_f1=%.4f",
            float(c_val),
            metrics["accuracy"],
            metrics["macro_f1"],
        )
        if metrics["macro_f1"] > best_metrics["macro_f1"]:
            best_c, best_model, best_metrics = float(c_val), pipe, metrics

    if best_model is None or best_c is None:
        raise RuntimeError("baseline.c_grid is empty")

    model_path = out_dir / "model.joblib"
    joblib.dump(best_model, model_path, compress=3)
    size_mb = file_size_mb(model_path)
    latency = _bench_cpu(
        best_model,
        x_val,
        warmup=int(cfg["benchmark"]["warmup_runs"]),
        runs=int(cfg["benchmark"]["timed_runs"]),
    )

    result = {
        "model_name": "tfidf_logreg",
        "best_C": best_c,
        "val_accuracy": best_metrics["accuracy"],
        "val_macro_f1": best_metrics["macro_f1"],
        "c_grid_results": grid_results,
        "model_size_mb": round(size_mb, 3),
        "val_latency_ms": latency,
    }
    write_json(result, out_dir / "val_metrics.json")
    log.info(
        "best C=%.1f val_f1=%.4f size=%.2fMB p50=%.3fms",
        best_c,
        best_metrics["macro_f1"],
        size_mb,
        latency["p50_ms"],
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: TF-IDF + Logistic Regression baseline.")
    parser.add_argument("--config", default="configs/base.yaml")
    train_baseline(parser.parse_args().config)


if __name__ == "__main__":
    main()
