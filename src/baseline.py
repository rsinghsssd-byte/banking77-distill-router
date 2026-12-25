"""Stage 1: Non-neural floor using TF-IDF (word + char n-grams) + Logistic Regression."""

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
    compute_classification_metrics,
    file_size_mb,
    load_config,
    save_json,
    set_seed,
    setup_logging,
)

logger = setup_logging("baseline")


def build_pipeline(cfg: dict[str, Any], c_value: float, seed: int) -> Pipeline:
    """Create the TF-IDF (word + char_wb) + LogisticRegression pipeline."""
    bcfg = cfg["baseline"]
    features = FeatureUnion(
        transformer_list=[
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=tuple(bcfg["word_ngram_range"]),
                    sublinear_tf=True,
                    min_df=int(bcfg["min_df"]),
                    lowercase=True,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=tuple(bcfg["char_ngram_range"]),
                    sublinear_tf=True,
                    min_df=int(bcfg["min_df"]),
                    lowercase=True,
                ),
            ),
        ]
    )
    clf = LogisticRegression(
        C=float(c_value),
        max_iter=int(bcfg["max_iter"]),
        random_state=seed,
    )
    return Pipeline([("features", features), ("clf", clf)])


def benchmark_single_query_cpu(
    model: Pipeline,
    texts: list[str],
    warmup_runs: int,
    timed_runs: int,
) -> dict[str, float]:
    """Measure single-query end-to-end CPU latency (vectorization + linear scoring)."""
    n = len(texts)
    for i in range(warmup_runs):
        _ = model.predict_proba([texts[i % n]])

    latencies_ms = np.empty(timed_runs, dtype=np.float64)
    for i in range(timed_runs):
        text = texts[i % n]
        t0 = time.perf_counter()
        _ = model.predict_proba([text])
        latencies_ms[i] = (time.perf_counter() - t0) * 1000.0

    mean_ms = float(latencies_ms.mean())
    return {
        "p50_ms": float(np.percentile(latencies_ms, 50)),
        "p95_ms": float(np.percentile(latencies_ms, 95)),
        "mean_ms": mean_ms,
        "qps": float(1000.0 / mean_ms) if mean_ms > 0 else 0.0,
    }


def train_baseline(config_path: str | Path = "configs/base.yaml") -> dict[str, Any]:
    """Tune C strictly on val, persist best TF-IDF + LogReg model and val metrics."""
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

    best_c: float | None = None
    best_model: Pipeline | None = None
    best_metrics: dict[str, float] = {"macro_f1": -1.0}
    c_results: list[dict[str, float]] = []

    for c_val in cfg["baseline"]["c_grid"]:
        logger.info("Training TF-IDF + LogReg with C=%.2f...", float(c_val))
        pipe = build_pipeline(cfg, float(c_val), seed)
        pipe.fit(x_train, y_train)
        preds = pipe.predict(x_val)
        metrics = compute_classification_metrics(y_val, preds)
        c_results.append({"C": float(c_val), **metrics})
        logger.info(
            "  C=%.2f -> val_accuracy=%.4f | val_macro_f1=%.4f",
            float(c_val),
            metrics["accuracy"],
            metrics["macro_f1"],
        )
        if metrics["macro_f1"] > best_metrics["macro_f1"]:
            best_c = float(c_val)
            best_model = pipe
            best_metrics = metrics

    assert best_model is not None and best_c is not None
    model_path = out_dir / "model.joblib"
    joblib.dump(best_model, model_path, compress=3)
    size_mb = file_size_mb(model_path)

    latency = benchmark_single_query_cpu(
        best_model,
        x_val,
        warmup_runs=int(cfg["benchmark"]["warmup_runs"]),
        timed_runs=int(cfg["benchmark"]["timed_runs"]),
    )

    result = {
        "model_name": "tfidf_logreg",
        "best_C": best_c,
        "val_accuracy": best_metrics["accuracy"],
        "val_macro_f1": best_metrics["macro_f1"],
        "c_grid_results": c_results,
        "model_size_mb": round(size_mb, 3),
        "val_latency_ms": latency,
    }
    save_json(result, out_dir / "val_metrics.json")
    logger.info(
        "Best TF-IDF+LogReg: C=%.2f | val_acc=%.4f | val_macro_f1=%.4f | "
        "size=%.2f MB | val_p50=%.3f ms | val_p95=%.3f ms",
        best_c,
        best_metrics["accuracy"],
        best_metrics["macro_f1"],
        size_mb,
        latency["p50_ms"],
        latency["p95_ms"],
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: TF-IDF + Logistic Regression baseline.")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    args = parser.parse_args()
    train_baseline(args.config)


if __name__ == "__main__":
    main()
