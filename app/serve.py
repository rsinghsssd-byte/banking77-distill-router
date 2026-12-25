"""Minimal FastAPI serving endpoint loading ONLY the INT8 ONNX student and tokenizer.

Strictly avoids importing PyTorch for lean CPU production serving.
"""

from __future__ import annotations

import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator
from transformers import AutoTokenizer


def _softmax(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float32)
    x = x - np.max(x, axis=-1, keepdims=True)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000, description="Cardmember support message.")
    top_k: int = Field(default=3, ge=1, le=10, description="Number of top intents to return.")

    @field_validator("text")
    @classmethod
    def strip_and_require_non_empty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("text must not be empty or whitespace-only.")
        return stripped


class TopKItem(BaseModel):
    intent: str
    confidence: float


class PredictResponse(BaseModel):
    intent: str
    confidence: float
    is_urgent: bool
    top_k: list[TopKItem]
    latency_ms: float


class BatchPredictRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=64)
    top_k: int = Field(default=3, ge=1, le=10)

    @field_validator("texts")
    @classmethod
    def validate_texts(cls, values: list[str]) -> list[str]:
        cleaned = [v.strip() for v in values]
        if any(not v for v in cleaned):
            raise ValueError("All texts in batch must be non-empty.")
        return cleaned


class BatchPredictResponse(BaseModel):
    predictions: list[PredictResponse]
    total_latency_ms: float


class RouterRuntime:
    """In-memory ONNX Runtime bundle loaded once during FastAPI startup."""

    def __init__(self) -> None:
        self.session: ort.InferenceSession | None = None
        self.tokenizer: Any = None
        self.id2label: dict[int, str] = {}
        self.urgent_intents: set[str] = set()
        self.max_length: int = 64
        self.model_path: str = ""

    def load(self) -> None:
        model_path = Path(
            os.getenv("ONNX_MODEL_PATH", "artifacts/onnx/student_distill_int8.onnx")
        )
        tokenizer_dir = Path(os.getenv("TOKENIZER_DIR", "artifacts/onnx/tokenizer"))
        config_path = Path(os.getenv("CONFIG_PATH", "configs/base.yaml"))

        if not model_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {model_path}")
        if not tokenizer_dir.exists():
            raise FileNotFoundError(f"Tokenizer directory not found: {tokenizer_dir}")

        intra_threads = 4
        inter_threads = 1
        max_length = 64
        urgent_intents: set[str] = set()

        if config_path.exists():
            cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            intra_threads = int(cfg.get("onnx", {}).get("intra_op_num_threads", 4))
            inter_threads = int(cfg.get("onnx", {}).get("inter_op_num_threads", 1))
            max_length = int(cfg.get("dataset", {}).get("max_length", 64))
            urgent_intents = set(cfg.get("urgent_intents", []))
            splits_dir = Path(cfg.get("paths", {}).get("splits_dir", "artifacts/splits"))
            eda_path = splits_dir / "eda_stats.json"
            if eda_path.exists():
                eda = json.loads(eda_path.read_text(encoding="utf-8"))
                max_length = int(eda.get("effective_max_length", max_length))

        label_map_path = tokenizer_dir / "label_map.json"
        if not label_map_path.exists():
            raise FileNotFoundError(f"label_map.json not found in {tokenizer_dir}")
        label_map = json.loads(label_map_path.read_text(encoding="utf-8"))
        self.id2label = {int(k): v for k, v in label_map["id2label"].items()}
        self.urgent_intents = set(label_map.get("urgent_intents", urgent_intents))
        self.max_length = max_length
        self.model_path = str(model_path)

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = intra_threads
        opts.inter_op_num_threads = inter_threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

    def predict_batch(self, texts: list[str], top_k: int) -> tuple[list[PredictResponse], float]:
        if self.session is None or self.tokenizer is None:
            raise RuntimeError("RouterRuntime is not initialized.")

        t0 = time.perf_counter()
        enc = self.tokenizer(
            texts,
            padding=len(texts) > 1,
            truncation=True,
            max_length=self.max_length,
            return_tensors="np",
        )
        logits = self.session.run(
            ["logits"],
            {
                "input_ids": enc["input_ids"].astype(np.int64),
                "attention_mask": enc["attention_mask"].astype(np.int64),
            },
        )[0]
        probs = _softmax(logits)
        total_ms = (time.perf_counter() - t0) * 1000.0
        per_item_ms = total_ms / len(texts)

        preds: list[PredictResponse] = []
        for row_probs in probs:
            top_indices = np.argsort(row_probs)[::-1][:top_k]
            top_items = [
                TopKItem(intent=self.id2label[int(i)], confidence=round(float(row_probs[i]), 6))
                for i in top_indices
            ]
            best = top_items[0]
            preds.append(
                PredictResponse(
                    intent=best.intent,
                    confidence=best.confidence,
                    is_urgent=best.intent in self.urgent_intents,
                    top_k=top_items,
                    latency_ms=round(per_item_ms, 3),
                )
            )
        return preds, round(total_ms, 3)


runtime = RouterRuntime()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    runtime.load()
    yield


app = FastAPI(
    title="Banking77 Distilled Intent Router",
    version="0.1.0",
    description="Low-latency CPU intent routing powered by dynamic INT8 ONNX TinyBERT.",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, Any]:
    if runtime.session is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    return {
        "status": "ok",
        "model_path": runtime.model_path,
        "num_labels": len(runtime.id2label),
        "max_length": runtime.max_length,
        "provider": "CPUExecutionProvider",
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    preds, _ = runtime.predict_batch([req.text], top_k=req.top_k)
    return preds[0]


@app.post("/predict_batch", response_model=BatchPredictResponse)
def predict_batch(req: BatchPredictRequest) -> BatchPredictResponse:
    preds, total_ms = runtime.predict_batch(req.texts, top_k=req.top_k)
    return BatchPredictResponse(predictions=preds, total_latency_ms=total_ms)
