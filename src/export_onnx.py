"""Stage 4: Export teacher & student models to ONNX and dynamically quantize student to INT8."""

from __future__ import annotations

import argparse
import inspect
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quant_pre_process, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data import get_effective_max_length, load_split
from src.utils import cleanup_memory, file_size_mb, load_config, save_json, setup_logging

logger = setup_logging("export_onnx")


class LogitsExportWrapper(nn.Module):
    """Wrap HF sequence classifier so ONNX graph emits a single raw logits tensor."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def create_ort_session(
    onnx_path: str | Path,
    intra_op_num_threads: int = 4,
    inter_op_num_threads: int = 1,
) -> ort.InferenceSession:
    """Create a deterministic CPU ONNX Runtime session."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(intra_op_num_threads)
    opts.inter_op_num_threads = int(inter_op_num_threads)
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(onnx_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


def export_model_to_onnx(
    model_dir: Path,
    onnx_path: Path,
    opset_version: int = 14,
) -> float:
    """Export a single PyTorch HF classifier directory on CPU to a verified single-file ONNX."""
    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Exporting '%s' -> '%s' (opset=%d)...", model_dir, onnx_path, opset_version)

    hf_model = AutoModelForSequenceClassification.from_pretrained(model_dir).to("cpu").eval()
    wrapper = LogitsExportWrapper(hf_model).eval()

    dummy_input_ids = torch.ones((2, 16), dtype=torch.long)
    dummy_attention_mask = torch.ones((2, 16), dtype=torch.long)

    export_kwargs: dict[str, Any] = {
        "input_names": ["input_ids", "attention_mask"],
        "output_names": ["logits"],
        "dynamic_axes": {
            "input_ids": {0: "batch_size", 1: "seq_len"},
            "attention_mask": {0: "batch_size", 1: "seq_len"},
            "logits": {0: "batch_size"},
        },
        "opset_version": opset_version,
        "do_constant_folding": True,
    }
    sig = inspect.signature(torch.onnx.export)
    if "dynamo" in sig.parameters:
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy_input_ids, dummy_attention_mask),
            str(onnx_path),
            **export_kwargs,
        )

    onnx.checker.check_model(str(onnx_path))
    size_mb = file_size_mb(onnx_path)
    logger.info("Verified ONNX model '%s' (%.2f MB).", onnx_path, size_mb)

    del wrapper, hf_model
    cleanup_memory()
    return size_mb


def _run_ort_logits(
    session: ort.InferenceSession,
    tokenizer: Any,
    texts: list[str],
    max_length: int,
    batch_size: int = 32,
) -> np.ndarray:
    outputs: list[np.ndarray] = []
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        enc = tokenizer(
            batch_texts,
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
        outputs.append(logits.astype(np.float32))
    return np.concatenate(outputs, axis=0)


def _check_dynamic_shapes(session: ort.InferenceSession, num_labels: int) -> None:
    for bsz, seq_len in [(1, 8), (1, 32), (8, 32)]:
        feed = {
            "input_ids": np.ones((bsz, seq_len), dtype=np.int64),
            "attention_mask": np.ones((bsz, seq_len), dtype=np.int64),
        }
        out = session.run(["logits"], feed)[0]
        assert out.shape == (bsz, num_labels), (
            f"Dynamic shape check failed for ({bsz}, {seq_len}): got {out.shape}"
        )
        assert np.isfinite(out).all(), f"Non-finite output for ({bsz}, {seq_len})"


def _preprocess_onnx(src_path: Path, prep_path: Path) -> Path:
    try:
        quant_pre_process(str(src_path), str(prep_path))
        logger.info("quant_pre_process succeeded -> '%s'.", prep_path)
        return prep_path
    except Exception as exc:
        logger.warning(
            "quant_pre_process failed (%s); retrying with skip_symbolic_shape=True.", exc
        )
        try:
            quant_pre_process(str(src_path), str(prep_path), skip_symbolic_shape=True)
            logger.info("quant_pre_process (skip_symbolic_shape=True) succeeded.")
            return prep_path
        except Exception as exc2:
            logger.warning(
                "quant_pre_process still failed (%s); quantizing raw FP32 graph directly.", exc2
            )
            return src_path


def _measure_val_parity(
    fp32_onnx: Path,
    int8_onnx: Path,
    tokenizer: Any,
    val_texts: list[str],
    max_length: int,
    intra_threads: int,
    inter_threads: int,
) -> dict[str, float]:
    fp32_sess = create_ort_session(fp32_onnx, intra_threads, inter_threads)
    fp32_logits = _run_ort_logits(fp32_sess, tokenizer, val_texts, max_length)
    del fp32_sess
    cleanup_memory()

    int8_sess = create_ort_session(int8_onnx, intra_threads, inter_threads)
    int8_logits = _run_ort_logits(int8_sess, tokenizer, val_texts, max_length)
    _check_dynamic_shapes(int8_sess, int8_logits.shape[1])
    del int8_sess
    cleanup_memory()

    agreement = float((fp32_logits.argmax(axis=-1) == int8_logits.argmax(axis=-1)).mean())
    max_abs_diff = float(np.abs(fp32_logits - int8_logits).max())
    mean_abs_diff = float(np.abs(fp32_logits - int8_logits).mean())
    return {
        "val_samples": len(val_texts),
        "top1_agreement_vs_fp32_onnx": agreement,
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": mean_abs_diff,
    }


def run_export_and_quantize(config_path: str | Path = "configs/base.yaml") -> dict[str, Any]:
    """Export teacher & distilled student to ONNX and dynamically quantize student to INT8."""
    cfg = load_config(config_path)
    ocfg = cfg["onnx"]
    opset = int(ocfg["opset_version"])
    intra_threads = int(ocfg["intra_op_num_threads"])
    inter_threads = int(ocfg["inter_op_num_threads"])
    parity_n = int(ocfg["parity_val_samples"])
    min_agree = float(ocfg["min_val_top1_agreement"])

    models_dir = Path(cfg["paths"]["models_dir"])
    splits_dir = Path(cfg["paths"]["splits_dir"])
    onnx_dir = Path(cfg["paths"]["onnx_dir"])
    onnx_dir.mkdir(parents=True, exist_ok=True)
    max_length = get_effective_max_length(cfg)

    teacher_dir = models_dir / "teacher"
    student_dir = models_dir / "student_distill"
    teacher_onnx = onnx_dir / "teacher_fp32.onnx"
    student_fp32_onnx = onnx_dir / "student_distill_fp32.onnx"
    student_prep_onnx = onnx_dir / "student_distill_prep.onnx"
    student_int8_onnx = onnx_dir / "student_distill_int8.onnx"
    tok_out_dir = onnx_dir / "tokenizer"

    # 1. Export Teacher FP32 ONNX
    teacher_size_mb = export_model_to_onnx(teacher_dir, teacher_onnx, opset_version=opset)

    # 2. Export Distilled Student FP32 ONNX
    student_fp32_size_mb = export_model_to_onnx(
        student_dir, student_fp32_onnx, opset_version=opset
    )

    # 3. Copy tokenizer & label_map.json for self-contained FastAPI serving
    if tok_out_dir.exists():
        shutil.rmtree(tok_out_dir)
    tok_out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(student_dir)
    tokenizer.save_pretrained(tok_out_dir)
    shutil.copy2(splits_dir / "label_map.json", tok_out_dir / "label_map.json")
    logger.info("Saved serving tokenizer + label_map.json to '%s'.", tok_out_dir)

    # 4. Pre-process & Dynamic INT8 Quantization (default all quantizable ops first)
    prep_input = _preprocess_onnx(student_fp32_onnx, student_prep_onnx)
    quant_mode = "default_all_ops"
    logger.info("Running dynamic INT8 quantization (%s)...", quant_mode)
    quantize_dynamic(
        model_input=str(prep_input),
        model_output=str(student_int8_onnx),
        weight_type=QuantType.QInt8,
    )

    # 5. Validate parity strictly on val split (never test!)
    val_rows = load_split(splits_dir, "val")[:parity_n]
    val_texts = [r["text"] for r in val_rows]

    parity = _measure_val_parity(
        student_fp32_onnx,
        student_int8_onnx,
        tokenizer,
        val_texts,
        max_length,
        intra_threads,
        inter_threads,
    )
    logger.info(
        "INT8 (%s) val parity: top1_agree=%.4f | mean_abs_diff=%.4f | size=%.2f MB",
        quant_mode,
        parity["top1_agreement_vs_fp32_onnx"],
        parity["mean_abs_diff"],
        file_size_mb(student_int8_onnx),
    )

    if parity["top1_agreement_vs_fp32_onnx"] < min_agree:
        logger.warning(
            "Top-1 agreement %.4f < %.4f; trying MatMul+Gemm only to compare parity.",
            parity["top1_agreement_vs_fp32_onnx"],
            min_agree,
        )
        alt_int8_onnx = onnx_dir / "student_distill_int8_matmul.onnx"
        quantize_dynamic(
            model_input=str(prep_input),
            model_output=str(alt_int8_onnx),
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["MatMul", "Gemm"],
        )
        alt_parity = _measure_val_parity(
            student_fp32_onnx,
            alt_int8_onnx,
            tokenizer,
            val_texts,
            max_length,
            intra_threads,
            inter_threads,
        )
        logger.info(
            "INT8 (matmul_gemm_only) val parity: top1_agree=%.4f | mean_abs_diff=%.4f | "
            "size=%.2f MB",
            alt_parity["top1_agreement_vs_fp32_onnx"],
            alt_parity["mean_abs_diff"],
            file_size_mb(alt_int8_onnx),
        )
        if alt_parity["top1_agreement_vs_fp32_onnx"] > parity["top1_agreement_vs_fp32_onnx"]:
            alt_int8_onnx.replace(student_int8_onnx)
            quant_mode = "matmul_gemm_only"
            parity = alt_parity
            logger.info("Selected matmul_gemm_only (higher val top-1 agreement).")
        else:
            alt_int8_onnx.unlink()
            logger.info(
                "Kept default_all_ops (%.4f >= %.4f and smaller disk footprint).",
                parity["top1_agreement_vs_fp32_onnx"],
                alt_parity["top1_agreement_vs_fp32_onnx"],
            )

    # 6. Clean up intermediate prep file to protect disk space
    if student_prep_onnx.exists():
        student_prep_onnx.unlink()
        logger.info("Removed intermediate file '%s'.", student_prep_onnx)

    student_int8_size_mb = file_size_mb(student_int8_onnx)
    summary = {
        "opset_version": opset,
        "quant_mode": quant_mode,
        "max_length": max_length,
        "sizes_mb": {
            "teacher_fp32_onnx": round(teacher_size_mb, 3),
            "student_distill_fp32_onnx": round(student_fp32_size_mb, 3),
            "student_distill_int8_onnx": round(student_int8_size_mb, 3),
        },
        "compression_ratios": {
            "teacher_to_student_fp32": round(teacher_size_mb / student_fp32_size_mb, 2),
            "student_fp32_to_int8": round(student_fp32_size_mb / student_int8_size_mb, 2),
            "teacher_to_student_int8": round(teacher_size_mb / student_int8_size_mb, 2),
        },
        "val_parity": parity,
    }
    save_json(summary, onnx_dir / "export_summary.json")
    logger.info(
        "Export complete | Teacher FP32=%.2f MB -> Student FP32=%.2f MB -> Student INT8=%.2f MB "
        "(%.2fx total compression).",
        teacher_size_mb,
        student_fp32_size_mb,
        student_int8_size_mb,
        summary["compression_ratios"]["teacher_to_student_int8"],
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 4: ONNX export & dynamic INT8 quantization."
    )
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    args = parser.parse_args()
    run_export_and_quantize(args.config)


if __name__ == "__main__":
    main()
