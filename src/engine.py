"""Shared PyTorch dataset, collator, optimizer, model loader, and logit collector."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from src.utils import get_logger

log = get_logger("engine")

_NO_DECAY_TERMS = ("bias", "LayerNorm.weight", "LayerNorm.bias")
_TINYBERT_SAFETENSORS_REV = "refs/pr/3"


class IntentDataset(Dataset):
    """Pre-tokenized text dataset carrying row IDs and optional teacher logits."""

    def __init__(
        self,
        rows: list[dict[str, Any]],
        tokenizer: Any,
        max_length: int,
        teacher_logits: np.ndarray | None = None,
    ) -> None:
        encoded = tokenizer(
            [r["text"] for r in rows],
            add_special_tokens=True,
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        self.input_ids: list[list[int]] = encoded["input_ids"]
        self.attention_mask: list[list[int]] = encoded["attention_mask"]
        self.labels: list[int] = [int(r["label"]) for r in rows]
        self.row_ids: list[int] = [int(r["row_id"]) for r in rows]

        if teacher_logits is not None and len(teacher_logits) != len(self.row_ids):
            raise ValueError(
                f"teacher_logits rows ({len(teacher_logits)}) != dataset rows ({len(self.row_ids)})"
            )
        self.teacher_logits = (
            teacher_logits.astype(np.float32, copy=False) if teacher_logits is not None else None
        )

    def __len__(self) -> int:
        return len(self.row_ids)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        # Coupling teacher_logits here keeps them aligned even when DataLoader shuffles.
        item: dict[str, Any] = {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "label": self.labels[idx],
            "row_id": self.row_ids[idx],
        }
        if self.teacher_logits is not None:
            item["teacher_logits"] = torch.from_numpy(self.teacher_logits[idx])
        return item


class DynamicPadCollator:
    """Pads each batch only to its longest sequence."""

    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(item["input_ids"]) for item in batch)
        bsz = len(batch)
        input_ids = torch.full((bsz, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        labels = torch.empty(bsz, dtype=torch.long)
        row_ids = torch.empty(bsz, dtype=torch.long)

        for i, item in enumerate(batch):
            seq_len = len(item["input_ids"])
            input_ids[i, :seq_len] = torch.tensor(item["input_ids"], dtype=torch.long)
            attention_mask[i, :seq_len] = torch.tensor(item["attention_mask"], dtype=torch.long)
            labels[i] = item["label"]
            row_ids[i] = item["row_id"]

        out: dict[str, torch.Tensor] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "label": labels,
            "row_id": row_ids,
        }
        if "teacher_logits" in batch[0]:
            out["teacher_logits"] = torch.stack(
                [item["teacher_logits"] for item in batch], dim=0
            ).to(dtype=torch.float32)
        return out


def build_adamw(model: torch.nn.Module, lr: float, weight_decay: float) -> torch.optim.AdamW:
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        target = no_decay if any(term in name for term in _NO_DECAY_TERMS) else decay
        target.append(param)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
    )


@torch.inference_mode()
def collect_logits(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run eval forward passes returning (logits_f32, labels_i64, row_ids_i64)."""
    model.eval()
    logits_parts, label_parts, id_parts = [], [], []
    for batch in loader:
        out = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
        )
        logits_parts.append(out.logits.to(dtype=torch.float32).cpu().numpy())
        label_parts.append(batch["label"].numpy())
        id_parts.append(batch["row_id"].numpy())
    return (
        np.concatenate(logits_parts, axis=0).astype(np.float32),
        np.concatenate(label_parts, axis=0).astype(np.int64),
        np.concatenate(id_parts, axis=0).astype(np.int64),
    )


def load_classifier(
    model_name: str,
    num_labels: int,
    id2label: dict[int, str],
    label2id: dict[str, int],
) -> tuple[Any, Any]:
    """Load HF classifier + tokenizer, falling back to safetensors PR for legacy .bin repos."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=num_labels, id2label=id2label, label2id=label2id
        )
        return model, tokenizer
    except Exception as exc:
        # PyTorch 2.6 blocks pre-1.6 pickle checkpoints under weights_only=True; load safetensors.
        log.warning("default load failed for %s (%s); loading safetensors PR", model_name, exc)
        config = AutoConfig.from_pretrained(
            model_name, num_labels=num_labels, id2label=id2label, label2id=label2id
        )
        sf_path = hf_hub_download(
            repo_id=model_name, filename="model.safetensors", revision=_TINYBERT_SAFETENSORS_REV
        )
        model = AutoModelForSequenceClassification.from_config(config)
        model.load_state_dict(load_file(sf_path), strict=False)
        return model, tokenizer


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
