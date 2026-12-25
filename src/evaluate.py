"""Stage 5: Master locked-test evaluation, high-urgency audit, calibration, charts & README."""

from __future__ import annotations

import argparse
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data import get_effective_max_length, load_label_map, load_split
from src.export_onnx import create_ort_session
from src.utils import (
    cleanup_memory,
    count_parameters,
    dir_size_mb,
    file_size_mb,
    load_config,
    save_json,
    setup_logging,
)

logger = setup_logging("evaluate")


def softmax_f32(logits: np.ndarray) -> np.ndarray:
    """Numerically stable float32 softmax over last axis."""
    x = logits.astype(np.float32)
    x = x - np.max(x, axis=-1, keepdims=True)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


def compute_calibration(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> dict[str, Any]:
    """Compute ECE, NLL, mean confidence, and reliability diagram bin statistics."""
    probs_f32 = probs.astype(np.float32)
    eps = 1e-12
    true_probs = np.clip(probs_f32[np.arange(len(labels)), labels], eps, 1.0)
    nll = float(-np.mean(np.log(true_probs)))

    confidences = probs_f32.max(axis=-1)
    preds = probs_f32.argmax(axis=-1)
    correct = (preds == labels).astype(np.float32)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_data: list[dict[str, float | int]] = []
    n = len(labels)

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        count = int(mask.sum())
        if count > 0:
            avg_conf = float(confidences[mask].mean())
            avg_acc = float(correct[mask].mean())
            ece += (count / n) * abs(avg_acc - avg_conf)
            bins_data.append(
                {
                    "bin_low": round(float(lo), 4),
                    "bin_high": round(float(hi), 4),
                    "count": count,
                    "confidence": round(avg_conf, 5),
                    "accuracy": round(avg_acc, 5),
                }
            )
        else:
            bins_data.append(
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
        "bins": bins_data,
    }


def compute_urgent_audit(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    id2label: dict[int, str],
    label2id: dict[str, int],
    urgent_intents: list[str],
) -> dict[str, Any]:
    """Compute per-intent precision/recall/F1 and top confusions for urgent banking intents."""
    num_labels = len(id2label)
    labels_all = np.arange(num_labels)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_all, average=None, zero_division=0
    )

    per_intent: dict[str, dict[str, float | int]] = {}
    urgent_recalls: list[float] = []
    urgent_f1s: list[float] = []
    for name in urgent_intents:
        idx = label2id[name]
        per_intent[name] = {
            "precision": round(float(precision[idx]), 5),
            "recall": round(float(recall[idx]), 5),
            "f1": round(float(f1[idx]), 5),
            "support": int(support[idx]),
        }
        urgent_recalls.append(float(recall[idx]))
        urgent_f1s.append(float(f1[idx]))

    urgent_id_set = {label2id[name] for name in urgent_intents}
    confusion_counter: Counter[tuple[str, str]] = Counter()
    for t, p in zip(y_true, y_pred, strict=True):
        if int(t) in urgent_id_set and int(t) != int(p):
            confusion_counter[(id2label[int(t)], id2label[int(p)])] += 1

    top_confusions = [
        {"true_intent": pair[0], "pred_intent": pair[1], "count": int(cnt)}
        for pair, cnt in confusion_counter.most_common(10)
    ]

    return {
        "urgent_macro_recall": float(np.mean(urgent_recalls)),
        "urgent_macro_f1": float(np.mean(urgent_f1s)),
        "per_intent": per_intent,
        "top_confusions": top_confusions,
    }


def _summarize_latency(latencies_ms: np.ndarray) -> dict[str, float]:
    mean_ms = float(latencies_ms.mean())
    return {
        "p50_ms": float(np.percentile(latencies_ms, 50)),
        "p95_ms": float(np.percentile(latencies_ms, 95)),
        "mean_ms": mean_ms,
        "qps": float(1000.0 / mean_ms) if mean_ms > 0 else 0.0,
    }


def _eval_tfidf(
    model_path: Path,
    texts: list[str],
    warmup_runs: int,
    timed_runs: int,
) -> tuple[np.ndarray, dict[str, float], float, int | None]:
    logger.info("Evaluating tfidf_logreg on locked test split...")
    pipe = joblib.load(model_path)
    probs = pipe.predict_proba(texts).astype(np.float32)

    n = len(texts)
    for i in range(warmup_runs):
        _ = pipe.predict_proba([texts[i % n]])
    lat = np.empty(timed_runs, dtype=np.float64)
    for i in range(timed_runs):
        t0 = time.perf_counter()
        _ = pipe.predict_proba([texts[i % n]])
        lat[i] = (time.perf_counter() - t0) * 1000.0

    size_mb = file_size_mb(model_path)
    del pipe
    cleanup_memory()
    return probs, _summarize_latency(lat), size_mb, None


def _eval_onnx_cpu(
    onnx_path: Path,
    tokenizer_dir: Path,
    texts: list[str],
    max_length: int,
    warmup_runs: int,
    timed_runs: int,
    intra_threads: int,
    inter_threads: int,
    label: str,
    param_count: int | None,
) -> tuple[np.ndarray, np.ndarray, dict[str, float], float, int | None]:
    logger.info("Evaluating %s (%s) on locked test split...", label, onnx_path.name)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    session = create_ort_session(onnx_path, intra_threads, inter_threads)

    all_logits: list[np.ndarray] = []
    batch_size = 64
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(
            texts[i : i + batch_size],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="np",
        )
        logits = session.run(
            ["logits"],
            {
                "input_ids": enc["input_ids"].astype(np.int64),
                "attention_mask": enc["attention_mask"].astype(np.int64),
            },
        )[0]
        all_logits.append(logits.astype(np.float32))
    full_logits = np.concatenate(all_logits, axis=0)
    probs = softmax_f32(full_logits)

    n = len(texts)
    for i in range(warmup_runs):
        enc = tokenizer(
            texts[i % n],
            truncation=True,
            max_length=max_length,
            return_tensors="np",
        )
        _ = session.run(
            ["logits"],
            {
                "input_ids": enc["input_ids"].astype(np.int64),
                "attention_mask": enc["attention_mask"].astype(np.int64),
            },
        )

    lat = np.empty(timed_runs, dtype=np.float64)
    for i in range(timed_runs):
        text = texts[i % n]
        t0 = time.perf_counter()
        enc = tokenizer(text, truncation=True, max_length=max_length, return_tensors="np")
        _ = session.run(
            ["logits"],
            {
                "input_ids": enc["input_ids"].astype(np.int64),
                "attention_mask": enc["attention_mask"].astype(np.int64),
            },
        )
        lat[i] = (time.perf_counter() - t0) * 1000.0

    size_mb = file_size_mb(onnx_path)
    del session, tokenizer
    cleanup_memory()
    return full_logits, probs, _summarize_latency(lat), size_mb, param_count


def _eval_pytorch_cpu(
    model_dir: Path,
    texts: list[str],
    max_length: int,
    warmup_runs: int,
    timed_runs: int,
    intra_threads: int,
    label: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, float], float, int]:
    logger.info("Evaluating %s (PyTorch CPU) on locked test split...", label)
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(intra_threads)

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to("cpu").eval()
    param_count = count_parameters(model)

    all_logits: list[np.ndarray] = []
    batch_size = 64
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tokenizer(
                texts[i : i + batch_size],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits
            all_logits.append(out.to(dtype=torch.float32).numpy())
    full_logits = np.concatenate(all_logits, axis=0)
    probs = softmax_f32(full_logits)

    n = len(texts)
    with torch.no_grad():
        for i in range(warmup_runs):
            enc = tokenizer(
                texts[i % n], truncation=True, max_length=max_length, return_tensors="pt"
            )
            _ = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits

        lat = np.empty(timed_runs, dtype=np.float64)
        for i in range(timed_runs):
            text = texts[i % n]
            t0 = time.perf_counter()
            enc = tokenizer(text, truncation=True, max_length=max_length, return_tensors="pt")
            _ = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits
            lat[i] = (time.perf_counter() - t0) * 1000.0

    weight_files = list(model_dir.glob("*.safetensors")) + list(model_dir.glob("*.bin"))
    size_mb = (
        sum(file_size_mb(p) for p in weight_files) if weight_files else dir_size_mb(model_dir)
    )
    torch.set_num_threads(prev_threads)
    del model, tokenizer
    cleanup_memory()
    return full_logits, probs, _summarize_latency(lat), size_mb, param_count


def _plot_pareto(results: dict[str, Any], out_path: Path) -> None:
    display = {
        "tfidf_logreg": ("TF-IDF + LogReg", "#64748b", "s"),
        "teacher_bert_fp32": ("Teacher BERT-base (FP32 ONNX)", "#dc2626", "o"),
        "student_hard_fp32": ("Student TinyBERT Hard (PyTorch CPU)", "#f59e0b", "^"),
        "student_distill_fp32": ("Student TinyBERT Distill (FP32 ONNX)", "#2563eb", "D"),
        "student_distill_int8": ("Student TinyBERT Distill (INT8 ONNX)", "#10b981", "*"),
    }
    fig, ax = plt.subplots(figsize=(9.0, 5.4), dpi=150)
    for key, (label, color, marker) in display.items():
        if key not in results:
            continue
        m = results[key]
        x = m["latency_ms"]["p50_ms"]
        y = m["macro_f1"] * 100.0
        size_mb = max(m["disk_size_mb"], 1.0)
        bubble = 80 + size_mb * 2.5
        ax.scatter(
            x,
            y,
            s=bubble,
            c=color,
            marker=marker,
            alpha=0.88,
            edgecolors="black",
            linewidths=0.8,
            label=f"{label} ({size_mb:.1f} MB)",
            zorder=4,
        )
        offset_y = 0.65 if key != "student_distill_fp32" else -1.15
        ax.annotate(
            f"{y:.2f}%\n{x:.2f} ms",
            (x, y),
            xytext=(0, 12 if offset_y > 0 else -24),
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


def _plot_calibration(results: dict[str, Any], out_path: Path) -> None:
    colors = {
        "tfidf_logreg": ("TF-IDF + LogReg", "#64748b"),
        "teacher_bert_fp32": ("Teacher BERT-base", "#dc2626"),
        "student_hard_fp32": ("Student Hard", "#f59e0b"),
        "student_distill_fp32": ("Student Distill FP32", "#2563eb"),
        "student_distill_int8": ("Student Distill INT8", "#10b981"),
    }
    fig, ax = plt.subplots(figsize=(7.6, 6.2), dpi=150)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, alpha=0.7, label="Perfect Calibration")

    for key, (label, color) in colors.items():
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


def _plot_urgent_recall(
    results: dict[str, Any],
    urgent_intents: list[str],
    out_path: Path,
) -> None:
    keys = [
        ("tfidf_logreg", "TF-IDF + LogReg", "#94a3b8"),
        ("teacher_bert_fp32", "Teacher BERT-base", "#dc2626"),
        ("student_hard_fp32", "Student Hard", "#f59e0b"),
        ("student_distill_int8", "Student Distill INT8", "#10b981"),
    ]
    present = [(k, lbl, c) for k, lbl, c in keys if k in results]
    n_intents = len(urgent_intents)
    y = np.arange(n_intents)
    height = 0.8 / len(present)

    fig, ax = plt.subplots(figsize=(10.5, 7.2), dpi=150)
    for idx, (k, lbl, color) in enumerate(present):
        recalls = [
            results[k]["urgent_audit"]["per_intent"][name]["recall"] for name in urgent_intents
        ]
        offset = (idx - (len(present) - 1) / 2.0) * height
        ax.barh(y + offset, recalls, height=height * 0.92, label=lbl, color=color, alpha=0.9)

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


def _build_markdown_report(summary: dict[str, Any], urgent_intents: list[str]) -> str:
    models = summary["models"]
    derived = summary["derived"]
    order = [
        ("tfidf_logreg", "TF-IDF (word+char) + LogReg"),
        ("teacher_bert_fp32", "Teacher: `bert-base-uncased` (FP32 ONNX)"),
        ("student_hard_fp32", "Control Student: TinyBERT Hard (PyTorch CPU)"),
        ("student_distill_fp32", "Distilled Student: TinyBERT (FP32 ONNX)"),
        ("student_distill_int8", "Distilled Student: TinyBERT (INT8 ONNX)"),
    ]

    lines = [
        "### Master Ablation Table (Locked Test Split, n=3,080)",
        "",
        "| System | Accuracy | Macro-F1 | Urgent Recall | ECE | p50 (ms) | p95 (ms) | QPS | Disk (MB) |",  # noqa: E501
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in order:
        if key not in models:
            continue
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
            f"- **Distillation Gain (FP32 vs Hard Control):** "
            f"`{derived['distillation_gain_macro_f1'] * 100:+.2f} pp` Macro-F1",
            f"- **Teacher Retention (INT8 ONNX vs Teacher):** "
            f"`{derived['int8_teacher_retention'] * 100:.2f}%` of teacher Macro-F1",
            f"- **Quantization Delta (INT8 vs FP32 Student):** "
            f"`{derived['quantization_delta_macro_f1'] * 100:+.2f} pp` Macro-F1",
            f"- **Test Teacher-Student Top-1 Fidelity (INT8):** "
            f"`{derived['test_teacher_student_int8_agreement'] * 100:.2f}%`",
            f"- **CPU Latency Speedup vs Teacher (p50 / p95):** "
            f"`{derived['speedup_p50_vs_teacher']:.2f}x` / "
            f"`{derived['speedup_p95_vs_teacher']:.2f}x`",
            f"- **Disk Footprint Reduction vs Teacher:** "
            f"`{derived['disk_compression_vs_teacher']:.2f}x` smaller",
            "",
            "### High-Urgency Financial Intent Recall Audit",
            "",
            "| Urgent Intent | Support | TF-IDF | Teacher | Hard Student | Distill INT8 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )

    for intent in urgent_intents:
        sup = models["teacher_bert_fp32"]["urgent_audit"]["per_intent"][intent]["support"]
        r_tf = models["tfidf_logreg"]["urgent_audit"]["per_intent"][intent]["recall"] * 100
        r_te = models["teacher_bert_fp32"]["urgent_audit"]["per_intent"][intent]["recall"] * 100
        r_ha = models["student_hard_fp32"]["urgent_audit"]["per_intent"][intent]["recall"] * 100
        r_in = models["student_distill_int8"]["urgent_audit"]["per_intent"][intent]["recall"] * 100
        lines.append(
            f"| `{intent}` | {sup} | {r_tf:.1f}% | {r_te:.1f}% | {r_ha:.1f}% | {r_in:.1f}% |"
        )

    top_conf = models["student_distill_int8"]["urgent_audit"]["top_confusions"]
    if top_conf:
        lines.extend(
            [
                "",
                "### Top Urgent-Intent Confusions (Distilled INT8 Student)",
                "",
                "| True Intent | Predicted Intent | Count |",
                "|---|---|---:|",
            ]
        )
        for item in top_conf[:5]:
            lines.append(
                f"| `{item['true_intent']}` | `{item['pred_intent']}` | {item['count']} |"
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


def _update_readme_results(readme_path: Path, markdown_block: str) -> None:
    if not readme_path.exists():
        logger.warning("README.md not found at '%s'; skipping auto-populate.", readme_path)
        return
    content = readme_path.read_text(encoding="utf-8")
    pattern = re.compile(r"<!-- RESULTS_START -->.*?<!-- RESULTS_END -->", re.DOTALL)
    replacement = f"<!-- RESULTS_START -->\n\n{markdown_block}\n<!-- RESULTS_END -->"
    if pattern.search(content):
        updated = pattern.sub(replacement, content)
        readme_path.write_text(updated, encoding="utf-8")
        logger.info("Auto-populated results section in '%s'.", readme_path)
    else:
        logger.warning("Markers <!-- RESULTS_START/END --> not found in README.md.")


def run_evaluation(config_path: str | Path = "configs/base.yaml") -> dict[str, Any]:
    """Run Stage 5 evaluation strictly on the locked official test split."""
    cfg = load_config(config_path)
    splits_dir = Path(cfg["paths"]["splits_dir"])
    models_dir = Path(cfg["paths"]["models_dir"])
    onnx_dir = Path(cfg["paths"]["onnx_dir"])
    reports_dir = Path(cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    max_length = get_effective_max_length(cfg)
    label_map = load_label_map(splits_dir)
    id2label = {int(k): v for k, v in label_map["id2label"].items()}
    label2id = {k: int(v) for k, v in label_map["label2id"].items()}
    urgent_intents = list(label_map["urgent_intents"])

    test_rows = load_split(splits_dir, "test")
    texts = [r["text"] for r in test_rows]
    y_true = np.array([int(r["label"]) for r in test_rows], dtype=np.int64)
    logger.info("Loaded locked test split: n=%d rows, %d classes.", len(y_true), len(id2label))

    warmup_runs = int(cfg["benchmark"]["warmup_runs"])
    timed_runs = int(cfg["benchmark"]["timed_runs"])
    n_bins = int(cfg["benchmark"]["calibration_bins"])
    intra_threads = int(cfg["onnx"]["intra_op_num_threads"])
    inter_threads = int(cfg["onnx"]["inter_op_num_threads"])

    teacher_meta = (
        Path(cfg["paths"]["teacher_logits_dir"]) / "metadata.json"
    )
    teacher_params = None
    if teacher_meta.exists():
        import json

        teacher_params = int(json.loads(teacher_meta.read_text())["param_count"])

    student_distill_meta = models_dir / "student_distill" / "val_metrics.json"
    student_params = None
    if student_distill_meta.exists():
        import json

        student_params = int(json.loads(student_distill_meta.read_text())["param_count"])

    def _package_metrics(
        probs: np.ndarray,
        latency: dict[str, float],
        disk_mb: float,
        param_count: int | None,
    ) -> dict[str, Any]:
        y_pred = probs.argmax(axis=-1)
        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
            "param_count": param_count,
            "disk_size_mb": round(disk_mb, 3),
            "latency_ms": {k: round(v, 4) for k, v in latency.items()},
            "calibration": compute_calibration(probs, y_true, n_bins=n_bins),
            "urgent_audit": compute_urgent_audit(
                y_true, y_pred, id2label, label2id, urgent_intents
            ),
        }

    results: dict[str, Any] = {}

    # 1. TF-IDF + LogReg
    tf_probs, tf_lat, tf_mb, tf_params = _eval_tfidf(
        models_dir / "tfidf_logreg" / "model.joblib", texts, warmup_runs, timed_runs
    )
    results["tfidf_logreg"] = _package_metrics(tf_probs, tf_lat, tf_mb, tf_params)

    # 2. Teacher BERT-base FP32 ONNX
    teacher_logits, teacher_probs, teacher_lat, teacher_mb, t_params = _eval_onnx_cpu(
        onnx_dir / "teacher_fp32.onnx",
        models_dir / "teacher",
        texts,
        max_length,
        warmup_runs,
        timed_runs,
        intra_threads,
        inter_threads,
        label="teacher_bert_fp32",
        param_count=teacher_params,
    )
    teacher_preds = teacher_logits.argmax(axis=-1)
    results["teacher_bert_fp32"] = _package_metrics(
        teacher_probs, teacher_lat, teacher_mb, t_params
    )
    del teacher_logits, teacher_probs

    # 3. Control Student Hard Labels (PyTorch CPU)
    _, hard_probs, hard_lat, hard_mb, h_params = _eval_pytorch_cpu(
        models_dir / "student_hard",
        texts,
        max_length,
        warmup_runs,
        timed_runs,
        intra_threads,
        label="student_hard_fp32",
    )
    results["student_hard_fp32"] = _package_metrics(hard_probs, hard_lat, hard_mb, h_params)
    del hard_probs

    # 4. Distilled Student FP32 ONNX
    _, dist_fp32_probs, dist_fp32_lat, dist_fp32_mb, df_params = _eval_onnx_cpu(
        onnx_dir / "student_distill_fp32.onnx",
        onnx_dir / "tokenizer",
        texts,
        max_length,
        warmup_runs,
        timed_runs,
        intra_threads,
        inter_threads,
        label="student_distill_fp32",
        param_count=student_params,
    )
    results["student_distill_fp32"] = _package_metrics(
        dist_fp32_probs, dist_fp32_lat, dist_fp32_mb, df_params
    )
    del dist_fp32_probs

    # 5. Distilled Student Dynamic INT8 ONNX
    int8_logits, int8_probs, int8_lat, int8_mb, di_params = _eval_onnx_cpu(
        onnx_dir / "student_distill_int8.onnx",
        onnx_dir / "tokenizer",
        texts,
        max_length,
        warmup_runs,
        timed_runs,
        intra_threads,
        inter_threads,
        label="student_distill_int8",
        param_count=student_params,
    )
    int8_preds = int8_logits.argmax(axis=-1)
    results["student_distill_int8"] = _package_metrics(int8_probs, int8_lat, int8_mb, di_params)
    del int8_logits, int8_probs

    teacher_f1 = results["teacher_bert_fp32"]["macro_f1"]
    hard_f1 = results["student_hard_fp32"]["macro_f1"]
    dist_fp32_f1 = results["student_distill_fp32"]["macro_f1"]
    int8_f1 = results["student_distill_int8"]["macro_f1"]

    derived = {
        "distillation_gain_macro_f1": round(dist_fp32_f1 - hard_f1, 6),
        "int8_teacher_retention": round(int8_f1 / teacher_f1, 6) if teacher_f1 > 0 else 0.0,
        "quantization_delta_macro_f1": round(int8_f1 - dist_fp32_f1, 6),
        "test_teacher_student_int8_agreement": round(
            float((int8_preds == teacher_preds).mean()), 6
        ),
        "speedup_p50_vs_teacher": round(
            results["teacher_bert_fp32"]["latency_ms"]["p50_ms"]
            / results["student_distill_int8"]["latency_ms"]["p50_ms"],
            2,
        ),
        "speedup_p95_vs_teacher": round(
            results["teacher_bert_fp32"]["latency_ms"]["p95_ms"]
            / results["student_distill_int8"]["latency_ms"]["p95_ms"],
            2,
        ),
        "disk_compression_vs_teacher": round(
            results["teacher_bert_fp32"]["disk_size_mb"]
            / results["student_distill_int8"]["disk_size_mb"],
            2,
        ),
    }

    summary = {
        "test_size": len(y_true),
        "num_labels": len(id2label),
        "max_length": max_length,
        "benchmark": {
            "warmup_runs": warmup_runs,
            "timed_runs": timed_runs,
            "intra_op_num_threads": intra_threads,
            "inter_op_num_threads": inter_threads,
        },
        "models": results,
        "derived": derived,
    }

    save_json(summary, reports_dir / "ablation_summary.json")
    markdown_report = _build_markdown_report(summary, urgent_intents)
    (reports_dir / "ablation_table.md").write_text(markdown_report, encoding="utf-8")

    _plot_pareto(results, reports_dir / "pareto_accuracy_vs_latency.png")
    _plot_calibration(results, reports_dir / "calibration_reliability.png")
    _plot_urgent_recall(results, urgent_intents, reports_dir / "urgent_intents_recall.png")
    _update_readme_results(Path("README.md"), markdown_report)

    logger.info("Evaluation complete! Saved reports and charts to '%s'.", reports_dir)
    logger.info(
        "INT8 Student: acc=%.2f%% | macro_f1=%.2f%% | p50=%.2f ms (%.2fx faster) | "
        "%.2f MB (%.2fx smaller)",
        results["student_distill_int8"]["accuracy"] * 100,
        int8_f1 * 100,
        results["student_distill_int8"]["latency_ms"]["p50_ms"],
        derived["speedup_p50_vs_teacher"],
        results["student_distill_int8"]["disk_size_mb"],
        derived["disk_compression_vs_teacher"],
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 5: Locked test evaluation & reports.")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    args = parser.parse_args()
    run_evaluation(args.config)


if __name__ == "__main__":
    main()
