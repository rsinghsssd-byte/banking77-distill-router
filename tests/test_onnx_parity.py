"""Parity tests for INT8 ONNX vs PyTorch student (on val split) and FastAPI smoke tests."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data import get_effective_max_length, load_split
from src.export_onnx import create_ort_session
from src.utils import load_config

CFG = load_config("configs/base.yaml")
SPLITS_DIR = Path(CFG["paths"]["splits_dir"])
STUDENT_DIR = Path(CFG["paths"]["models_dir"]) / "student_distill"
INT8_ONNX = Path(CFG["paths"]["onnx_dir"]) / "student_distill_int8.onnx"
TOKENIZER_DIR = Path(CFG["paths"]["onnx_dir"]) / "tokenizer"


def test_int8_onnx_vs_pytorch_parity_on_val() -> None:
    if not INT8_ONNX.exists() or not STUDENT_DIR.exists():
        pytest.skip("Exported INT8 ONNX model not available yet (run Stage 4).")

    val_rows = load_split(SPLITS_DIR, "val")[:64]
    texts = [r["text"] for r in val_rows]
    max_length = get_effective_max_length(CFG)

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR)
    pt_model = AutoModelForSequenceClassification.from_pretrained(STUDENT_DIR).to("cpu").eval()
    sess = create_ort_session(INT8_ONNX, intra_op_num_threads=2, inter_op_num_threads=1)

    enc_pt = tokenizer(
        texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
    )
    with torch.no_grad():
        pt_logits = pt_model(
            input_ids=enc_pt["input_ids"],
            attention_mask=enc_pt["attention_mask"],
        ).logits.numpy()

    onnx_logits = sess.run(
        ["logits"],
        {
            "input_ids": enc_pt["input_ids"].numpy().astype(np.int64),
            "attention_mask": enc_pt["attention_mask"].numpy().astype(np.int64),
        },
    )[0]

    assert onnx_logits.shape == (64, 77)
    assert onnx_logits.dtype == np.float32
    assert np.isfinite(onnx_logits).all()

    agreement = float((pt_logits.argmax(axis=-1) == onnx_logits.argmax(axis=-1)).mean())
    assert agreement >= 0.95, f"INT8 ONNX vs PyTorch top-1 agreement too low: {agreement:.4f}"


def test_onnx_dynamic_sequence_lengths() -> None:
    if not INT8_ONNX.exists():
        pytest.skip("Exported INT8 ONNX model not available yet (run Stage 4).")

    sess = create_ort_session(INT8_ONNX, intra_op_num_threads=2, inter_op_num_threads=1)
    for seq_len in (8, 48):
        out = sess.run(
            ["logits"],
            {
                "input_ids": np.ones((2, seq_len), dtype=np.int64),
                "attention_mask": np.ones((2, seq_len), dtype=np.int64),
            },
        )[0]
        assert out.shape == (2, 77)
        assert np.isfinite(out).all()


def test_serve_does_not_import_torch() -> None:
    source = Path("app/serve.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("torch"), "app/serve.py must not import torch!"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("torch"), "app/serve.py must not import torch!"


def test_fastapi_serve_smoke() -> None:
    if not INT8_ONNX.exists() or not TOKENIZER_DIR.exists():
        pytest.skip("Exported INT8 ONNX artifacts not available yet (run Stage 4).")

    from app.serve import app

    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        body = r_health.json()
        assert body["status"] == "ok"
        assert body["num_labels"] == 77
        assert body["provider"] == "CPUExecutionProvider"

        r_pred = client.post(
            "/predict",
            json={"text": "Someone stole my card and made unauthorized charges!", "top_k": 3},
        )
        assert r_pred.status_code == 200
        pred = r_pred.json()
        assert isinstance(pred["intent"], str)
        assert 0.0 <= pred["confidence"] <= 1.0
        assert isinstance(pred["is_urgent"], bool)
        assert len(pred["top_k"]) == 3
        assert pred["latency_ms"] >= 0.0

        r_bad = client.post("/predict", json={"text": "   "})
        assert r_bad.status_code == 422
