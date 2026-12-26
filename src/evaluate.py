"""Stage 4: Locked-test evaluation, urgent-intent audit, calibration, charts, and README sync."""

from __future__ import annotations

import argparse
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data import get_max_length, load_label_map, load_split
from src.plotting import plot_calibration, plot_pareto, plot_urgent_recall
from src.utils import (
    cleanup_memory,
    count_parameters,
    dir_size_mb,
    file_size_mb,
    get_logger,
    load_config,
    softmax,
    summarize_latencies,
    write_json,
)

log = get_logger("evaluate")

REPORT_ORDER = [
    ("tfidf_logreg", "TF-IDF (word+char) + LogReg"),
    ("teacher_bert", "Teacher: `bert-base-uncased`"),
    ("student_hard", "Control Student: TinyBERT (Hard Labels)"),
    ("student_distill", "Distilled Student: TinyBERT (Distilled)"),
]


def compute_calibration(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> dict[str, Any]:
    probs_f32 = probs.astype(np.float32)
    nll = float(-np.mean(np.log(np.clip(probs_f32[np.arange(len(labels)), labels], 1e-12, 1.0))))
    confidences = probs_f32.max(axis=-1)
    correct = (probs_f32.argmax(axis=-1) == labels).astype(np.float32)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins: list[dict[str, float | int]] = []
    n = len(labels)

    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (
            (confidences >= lo) & (confidences <= hi)
            if i == 0
            else (confidences > lo) & (confidences <= hi)
        )
        count = int(mask.sum())
        if count > 0:
            avg_conf = float(confidences[mask].mean())
            avg_acc = float(correct[mask].mean())
            ece += (count / n) * abs(avg_acc - avg_conf)
            bins.append(
                {
                    "bin_low": round(float(lo), 4),
                    "bin_high": round(float(hi), 4),
                    "count": count,
                    "confidence": round(avg_conf, 5),
                    "accuracy": round(avg_acc, 5),
                }
            )
        else:
            bins.append(
                {
                    "bin_low": round(float(lo), 4),
                    "bin_high": round(float(hi), 4),
                    "count": 0,
                    "confidence": 0.0,
                    "accuracy": 0.0,
                }
            )

    return {
        "ece": float(ece),
        "nll": nll,
        "mean_confidence": float(confidences.mean()),
        "bins": bins,
    }


def compute_urgent_audit(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    id2label: dict[int, str],
    label2id: dict[str, int],
    urgent_intents: list[str],
) -> dict[str, Any]:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=np.arange(len(id2label)), average=None, zero_division=0
    )
    per_intent = {
        name: {
            "precision": round(float(precision[label2id[name]]), 5),
            "recall": round(float(recall[label2id[name]]), 5),
            "f1": round(float(f1[label2id[name]]), 5),
            "support": int(support[label2id[name]]),
        }
        for name in urgent_intents
    }
    urgent_ids = {label2id[name] for name in urgent_intents}
    confusions = Counter(
        (id2label[int(t)], id2label[int(p)])
        for t, p in zip(y_true, y_pred, strict=True)
        if int(t) in urgent_ids and int(t) != int(p)
    )
    return {
        "urgent_macro_recall": float(np.mean([v["recall"] for v in per_intent.values()])),
        "urgent_macro_f1": float(np.mean([v["f1"] for v in per_intent.values()])),
        "per_intent": per_intent,
        "top_confusions": [
            {"true_intent": true, "pred_intent": pred, "count": int(cnt)}
            for (true, pred), cnt in confusions.most_common(10)
        ],
    }


def _eval_tfidf(
    model_path: Path, texts: list[str], warmup: int, runs: int
) -> tuple[np.ndarray, dict[str, float], float, None]:
    log.info("evaluating tfidf_logreg")
    pipe = joblib.load(model_path)
    probs = pipe.predict_proba(texts).astype(np.float32)

    n = len(texts)
    for i in range(warmup):
        pipe.predict_proba([texts[i % n]])
    lat = np.empty(runs, dtype=np.float64)
    for i in range(runs):
        t0 = time.perf_counter()
        pipe.predict_proba([texts[i % n]])
        lat[i] = (time.perf_counter() - t0) * 1000.0

    size_mb = file_size_mb(model_path)
    del pipe
    cleanup_memory()
    return probs, summarize_latencies(lat), size_mb, None


def _eval_pytorch_cpu(
    model_dir: Path,
    texts: list[str],
    max_length: int,
    warmup: int,
    runs: int,
    num_threads: int,
    label: str,
) -> tuple[np.ndarray, dict[str, float], float, int]:
    log.info("evaluating %s (CPU, threads=%d)", label, num_threads)
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(num_threads)

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to("cpu").eval()
    params = count_parameters(model)

    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for i in range(0, len(texts), 64):
            enc = tokenizer(
                texts[i : i + 64],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits
            chunks.append(logits.to(dtype=torch.float32).numpy())

        n = len(texts)
        for i in range(warmup):
            enc = tokenizer(
                texts[i % n], truncation=True, max_length=max_length, return_tensors="pt"
            )
            model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])

        lat = np.empty(runs, dtype=np.float64)
        for i in range(runs):
            t0 = time.perf_counter()
            enc = tokenizer(
                texts[i % n], truncation=True, max_length=max_length, return_tensors="pt"
            )
            model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
            lat[i] = (time.perf_counter() - t0) * 1000.0

    weights = list(model_dir.glob("*.safetensors")) + list(model_dir.glob("*.bin"))
    size_mb = sum(file_size_mb(p) for p in weights) if weights else dir_size_mb(model_dir)
    torch.set_num_threads(prev_threads)
    del model, tokenizer
    cleanup_memory()
    return softmax(np.concatenate(chunks, axis=0)), summarize_latencies(lat), size_mb, params


def format_report(summary: dict[str, Any], urgent_intents: list[str]) -> str:
    models, derived = summary["models"], summary["derived"]
    lines = [
        "### Master Ablation Table (Locked Test Split, n=3,080)",
        "",
        "| System | Accuracy | Macro-F1 | Urgent Recall | ECE | p50 (ms) | p95 (ms) | QPS | Disk (MB) |",  # noqa: E501
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in REPORT_ORDER:
        m = models[key]
        lines.append(
            f"| {label} | {m['accuracy'] * 100:.2f}% | {m['macro_f1'] * 100:.2f}% | "
            f"{m['urgent_audit']['urgent_macro_recall'] * 100:.2f}% | "
            f"{m['calibration']['ece']:.4f} | "
            f"{m['latency_ms']['p50_ms']:.2f} | {m['latency_ms']['p95_ms']:.2f} | "
            f"{m['latency_ms']['qps']:.1f} | {m['disk_size_mb']:.2f} |"
        )

    lines.extend(
        [
            "",
            "### Key Compression & Distillation Takeaways",
            "",
            f"- **Distillation Gain (vs Hard Control):** "
            f"`{derived['distillation_gain_macro_f1'] * 100:+.2f} pp` Macro-F1",
            f"- **Teacher Retention (Distilled Student vs Teacher):** "
            f"`{derived['student_teacher_retention'] * 100:.2f}%` of teacher Macro-F1",
            f"- **Test Teacher-Student Top-1 Fidelity:** "
            f"`{derived['test_teacher_student_agreement'] * 100:.2f}%`",
            f"- **CPU Latency Speedup vs Teacher (p50 / p95):** "
            f"`{derived['speedup_p50_vs_teacher']:.2f}x` / "
            f"`{derived['speedup_p95_vs_teacher']:.2f}x`",
            f"- **Disk Footprint Reduction vs Teacher:** "
            f"`{derived['disk_compression_vs_teacher']:.2f}x` smaller",
            "",
            "### High-Urgency Financial Intent Recall Audit",
            "",
            "| Urgent Intent | Support | TF-IDF | Teacher | Hard Student | Distill Student |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for intent in urgent_intents:
        sup = models["teacher_bert"]["urgent_audit"]["per_intent"][intent]["support"]
        recalls = [
            models[k]["urgent_audit"]["per_intent"][intent]["recall"] * 100
            for k in ("tfidf_logreg", "teacher_bert", "student_hard", "student_distill")
        ]
        lines.append(
            f"| `{intent}` | {sup} | {recalls[0]:.1f}% | {recalls[1]:.1f}% | "
            f"{recalls[2]:.1f}% | {recalls[3]:.1f}% |"
        )

    top_conf = models["student_distill"]["urgent_audit"]["top_confusions"]
    if top_conf:
        lines.extend(
            [
                "",
                "### Top Urgent-Intent Confusions (Distilled Student)",
                "",
                "| True Intent | Predicted Intent | Count |",
                "|---|---|---:|",
                *[
                    f"| `{c['true_intent']}` | `{c['pred_intent']}` | {c['count']} |"
                    for c in top_conf[:5]
                ],
            ]
        )

    lines.extend(
        [
            "",
            "### Generated Figures",
            "",
            "- Token length EDA: `reports/token_length_distribution.png`",
            "- Pareto frontier (Macro-F1 vs CPU latency): `reports/pareto_accuracy_vs_latency.png`",
            "- Calibration reliability curves: `reports/calibration_reliability.png`",
            "- High-urgency recall comparison: `reports/urgent_intents_recall.png`",
        ]
    )
    return "\n".join(lines) + "\n"


def sync_readme(readme_path: Path, markdown_block: str) -> None:
    if not readme_path.exists():
        return
    content = readme_path.read_text(encoding="utf-8")
    pattern = re.compile(r"<!-- RESULTS_START -->.*?<!-- RESULTS_END -->", re.DOTALL)
    if pattern.search(content):
        updated = pattern.sub(
            f"<!-- RESULTS_START -->\n\n{markdown_block}\n<!-- RESULTS_END -->", content
        )
        readme_path.write_text(updated, encoding="utf-8")


def run_evaluation(config_path: str | Path = "configs/base.yaml") -> dict[str, Any]:
    cfg = load_config(config_path)
    splits_dir = Path(cfg["paths"]["splits_dir"])
    models_dir = Path(cfg["paths"]["models_dir"])
    reports_dir = Path(cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    max_length = get_max_length(cfg)
    label_map = load_label_map(splits_dir)
    id2label = {int(k): v for k, v in label_map["id2label"].items()}
    label2id = {k: int(v) for k, v in label_map["label2id"].items()}
    urgent_intents = list(label_map["urgent_intents"])

    test_rows = load_split(splits_dir, "test")
    texts = [r["text"] for r in test_rows]
    y_true = np.array([int(r["label"]) for r in test_rows], dtype=np.int64)
    log.info("locked test split n=%d classes=%d", len(y_true), len(id2label))

    bcfg = cfg["benchmark"]
    threads, warmup, runs, n_bins = (
        int(bcfg["cpu_num_threads"]),
        int(bcfg["warmup_runs"]),
        int(bcfg["timed_runs"]),
        int(bcfg["calibration_bins"]),
    )

    def package(
        probs: np.ndarray, latency: dict[str, float], disk_mb: float, params: int | None
    ) -> dict[str, Any]:
        y_pred = probs.argmax(axis=-1)
        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
            "param_count": params,
            "disk_size_mb": round(disk_mb, 3),
            "latency_ms": {k: round(v, 4) for k, v in latency.items()},
            "calibration": compute_calibration(probs, y_true, n_bins=n_bins),
            "urgent_audit": compute_urgent_audit(
                y_true, y_pred, id2label, label2id, urgent_intents
            ),
        }

    results: dict[str, Any] = {}
    tf_probs, tf_lat, tf_mb, tf_params = _eval_tfidf(
        models_dir / "tfidf_logreg" / "model.joblib", texts, warmup, runs
    )
    results["tfidf_logreg"] = package(tf_probs, tf_lat, tf_mb, tf_params)

    preds_by_key: dict[str, np.ndarray] = {}
    for key in ("teacher_bert", "student_hard", "student_distill"):
        subdir = "teacher" if key == "teacher_bert" else key
        probs, lat, mb, params = _eval_pytorch_cpu(
            models_dir / subdir, texts, max_length, warmup, runs, threads, key
        )
        preds_by_key[key] = probs.argmax(axis=-1)
        results[key] = package(probs, lat, mb, params)
        del probs

    teacher_f1 = results["teacher_bert"]["macro_f1"]
    dist_f1 = results["student_distill"]["macro_f1"]
    derived = {
        "distillation_gain_macro_f1": round(dist_f1 - results["student_hard"]["macro_f1"], 6),
        "student_teacher_retention": round(dist_f1 / teacher_f1, 6) if teacher_f1 > 0 else 0.0,
        "test_teacher_student_agreement": round(
            float((preds_by_key["student_distill"] == preds_by_key["teacher_bert"]).mean()), 6
        ),
        "speedup_p50_vs_teacher": round(
            results["teacher_bert"]["latency_ms"]["p50_ms"]
            / results["student_distill"]["latency_ms"]["p50_ms"],
            2,
        ),
        "speedup_p95_vs_teacher": round(
            results["teacher_bert"]["latency_ms"]["p95_ms"]
            / results["student_distill"]["latency_ms"]["p95_ms"],
            2,
        ),
        "disk_compression_vs_teacher": round(
            results["teacher_bert"]["disk_size_mb"] / results["student_distill"]["disk_size_mb"], 2
        ),
    }

    summary = {
        "test_size": len(y_true),
        "num_labels": len(id2label),
        "max_length": max_length,
        "benchmark": {"cpu_num_threads": threads, "warmup_runs": warmup, "timed_runs": runs},
        "models": results,
        "derived": derived,
    }
    write_json(summary, reports_dir / "ablation_summary.json")
    markdown = format_report(summary, urgent_intents)
    (reports_dir / "ablation_table.md").write_text(markdown, encoding="utf-8")

    plot_pareto(results, reports_dir / "pareto_accuracy_vs_latency.png")
    plot_calibration(results, reports_dir / "calibration_reliability.png")
    plot_urgent_recall(results, urgent_intents, reports_dir / "urgent_intents_recall.png")
    sync_readme(Path("README.md"), markdown)

    log.info(
        "distilled acc=%.2f%% macro_f1=%.2f%% p50=%.2fms (%.2fx faster) "
        "size=%.2fMB (%.2fx smaller)",
        results["student_distill"]["accuracy"] * 100,
        dist_f1 * 100,
        results["student_distill"]["latency_ms"]["p50_ms"],
        derived["speedup_p50_vs_teacher"],
        results["student_distill"]["disk_size_mb"],
        derived["disk_compression_vs_teacher"],
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4: Locked-test evaluation and reports.")
    parser.add_argument("--config", default="configs/base.yaml")
    run_evaluation(parser.parse_args().config)


if __name__ == "__main__":
    main()
