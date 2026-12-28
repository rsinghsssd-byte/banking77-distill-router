"""Inference and FastAPI smoke tests for the distilled TinyBERT router."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data import get_max_length, load_split
from src.utils import load_config

CFG = load_config("configs/base.yaml")
SPLITS_DIR = Path(CFG["paths"]["splits_dir"])
STUDENT_DIR = Path(CFG["paths"]["models_dir"]) / "student_distill"


def test_student_checkpoint_val_inference() -> None:
    if not STUDENT_DIR.exists():
        pytest.skip("distilled student checkpoint not found")

    texts = [r["text"] for r in load_split(SPLITS_DIR, "val")[:32]]
    tokenizer = AutoTokenizer.from_pretrained(STUDENT_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(STUDENT_DIR).to("cpu").eval()
    enc = tokenizer(
        texts, padding=True, truncation=True, max_length=get_max_length(CFG), return_tensors="pt"
    )
    with torch.inference_mode():
        logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits.to(
            dtype=torch.float32
        )

    assert logits.shape == (32, 77)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()

    for seq_len in (8, 48):
        out = model(
            input_ids=torch.ones((2, seq_len), dtype=torch.long),
            attention_mask=torch.ones((2, seq_len), dtype=torch.long),
        ).logits
        assert out.shape == (2, 77)
        assert torch.isfinite(out).all()


def test_fastapi_serve_smoke() -> None:
    if not STUDENT_DIR.exists():
        pytest.skip("distilled student checkpoint not found")

    from app.serve import app

    with TestClient(app) as client:
        index = client.get("/")
        assert index.status_code == 200
        assert "text/html" in index.headers["content-type"]

        for route in ("/flow.html", "/flow"):
            flow_page = client.get(route)
            assert flow_page.status_code == 200
            assert "text/html" in flow_page.headers["content-type"]

        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "student_distill" in metrics.json()["models"]

        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert health.json()["num_labels"] == 77
        assert health.json()["device"] == "cpu"

        pred = client.post(
            "/predict",
            json={"text": "Someone stole my card and made unauthorized charges!", "top_k": 3},
        )
        assert pred.status_code == 200
        body = pred.json()
        assert isinstance(body["intent"], str)
        assert 0.0 <= body["confidence"] <= 1.0
        assert isinstance(body["is_urgent"], bool)
        assert len(body["top_k"]) == 3
        assert body["latency_ms"] >= 0.0

        batch = client.post(
            "/predict_batch",
            json={"texts": ["I lost my card", "How do I check my balance?"], "top_k": 2},
        )
        assert batch.status_code == 200
        assert len(batch.json()["predictions"]) == 2
        assert batch.json()["total_latency_ms"] >= 0.0

        assert client.post("/predict", json={"text": "   "}).status_code == 422

        preflight = client.options(
            "/predict",
            headers={
                "Origin": "https://example.vercel.app",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Content-Type",
            },
        )
        assert preflight.status_code == 200
        assert "access-control-allow-origin" in preflight.headers

        from app.serve import runtime

        model_ref = runtime.model
        tokenizer_ref = runtime.tokenizer
        runtime.load()
        assert runtime.model is model_ref
        assert runtime.tokenizer is tokenizer_ref
