"""FastAPI CPU inference service and web UI for the distilled TinyBERT router."""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.utils import load_config, read_json, softmax

STATIC_DIR = Path(__file__).parent / "static"


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=10)

    @field_validator("text")
    @classmethod
    def require_non_empty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("text must not be empty")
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
            raise ValueError("all texts must be non-empty")
        return cleaned


class BatchPredictResponse(BaseModel):
    predictions: list[PredictResponse]
    total_latency_ms: float


def _resolve_dir(env_name: str, default: str, docker_fallback: str) -> Path:
    explicit = os.getenv(env_name)
    if explicit:
        return Path(explicit)
    local_path = Path(default)
    return local_path if local_path.exists() else Path(docker_fallback)


class RouterRuntime:
    def __init__(self) -> None:
        self.model: Any = None
        self.tokenizer: Any = None
        self.id2label: dict[int, str] = {}
        self.urgent_intents: set[str] = set()
        self.max_length: int = 64
        self.model_dir: str = ""

    def load(self) -> None:
        if self.model is not None and self.tokenizer is not None:
            return

        model_dir = _resolve_dir("MODEL_DIR", "artifacts/models/student_distill", "/app/model")
        splits_dir = _resolve_dir("SPLITS_DIR", "artifacts/splits", "/app/splits")
        config_path = Path(os.getenv("CONFIG_PATH", "configs/base.yaml"))
        if not model_dir.exists():
            raise FileNotFoundError(f"model directory not found: {model_dir}")

        cpu_threads, max_length = 4, 64
        urgent_intents: set[str] = set()

        if config_path.exists():
            cfg = load_config(config_path)
            cpu_threads = int(cfg.get("benchmark", {}).get("cpu_num_threads", 4))
            max_length = int(cfg.get("dataset", {}).get("max_length", 64))
            urgent_intents = set(cfg.get("urgent_intents", []))
            if not os.getenv("SPLITS_DIR"):
                cfg_splits = Path(cfg.get("paths", {}).get("splits_dir", "artifacts/splits"))
                if cfg_splits.exists():
                    splits_dir = cfg_splits

        env_threads = os.getenv("CPU_NUM_THREADS")
        if env_threads:
            cpu_threads = int(env_threads)

        eda_path = splits_dir / "eda_stats.json"
        if eda_path.exists():
            max_length = int(read_json(eda_path).get("effective_max_length", max_length))

        torch.set_num_threads(cpu_threads)
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to("cpu").eval()

        label_map_path = splits_dir / "label_map.json"
        if label_map_path.exists():
            label_map = read_json(label_map_path)
            self.id2label = {int(k): v for k, v in label_map["id2label"].items()}
            self.urgent_intents = set(label_map.get("urgent_intents", urgent_intents))
        else:
            self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}
            self.urgent_intents = urgent_intents

        self.max_length = max_length
        self.model_dir = str(model_dir)

    def predict_batch(self, texts: list[str], top_k: int) -> tuple[list[PredictResponse], float]:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("router runtime is not loaded")

        t0 = time.perf_counter()
        with torch.inference_mode():
            enc = self.tokenizer(
                texts,
                padding=len(texts) > 1,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            logits = (
                self.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
                .logits.to(dtype=torch.float32)
                .numpy()
            )
        probs = softmax(logits)
        total_ms = (time.perf_counter() - t0) * 1000.0
        per_item_ms = round(total_ms / len(texts), 3)

        preds = []
        for row in probs:
            top_idx = np.argsort(row)[::-1][:top_k]
            items = [
                TopKItem(intent=self.id2label[int(i)], confidence=round(float(row[i]), 6))
                for i in top_idx
            ]
            best = items[0]
            preds.append(
                PredictResponse(
                    intent=best.intent,
                    confidence=best.confidence,
                    is_urgent=best.intent in self.urgent_intents,
                    top_k=items,
                    latency_ms=per_item_ms,
                )
            )
        return preds, round(total_ms, 3)


runtime = RouterRuntime()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    runtime.load()
    yield


app = FastAPI(title="Banking77 Distilled Intent Router", version="0.1.0", lifespan=lifespan)

allowed_origins = [
    origin.strip() for origin in os.getenv("ALLOWED_ORIGINS", "*").split(",") if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
    allow_credentials=False,
)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    page = STATIC_DIR / "index.html"
    if not page.exists():
        raise HTTPException(status_code=404, detail="UI not found")
    return FileResponse(page)


@app.get("/flow", include_in_schema=False)
@app.get("/flow.html", include_in_schema=False)
def flow() -> FileResponse:
    page = STATIC_DIR / "flow.html"
    if not page.exists():
        raise HTTPException(status_code=404, detail="Flow page not found")
    return FileResponse(page)


@app.get("/health")
def health() -> dict[str, Any]:
    if runtime.model is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    return {
        "status": "ok",
        "model_dir": runtime.model_dir,
        "num_labels": len(runtime.id2label),
        "max_length": runtime.max_length,
        "device": "cpu",
    }


@app.get("/metrics")
def metrics() -> dict[str, Any]:
    summary_path = Path(os.getenv("SUMMARY_PATH", "reports/ablation_summary.json"))
    if not summary_path.exists():
        raise HTTPException(status_code=404, detail="ablation summary not found")
    return read_json(summary_path)


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    preds, _ = runtime.predict_batch([req.text], top_k=req.top_k)
    return preds[0]


@app.post("/predict_batch", response_model=BatchPredictResponse)
def predict_batch(req: BatchPredictRequest) -> BatchPredictResponse:
    preds, total_ms = runtime.predict_batch(req.texts, top_k=req.top_k)
    return BatchPredictResponse(predictions=preds, total_latency_ms=total_ms)
