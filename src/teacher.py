"""Stage 2: Fine-tune BERT-base teacher (or load checkpoint) and cache FP32 logits."""

from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from src.data import get_effective_max_length, load_label_map, load_split
from src.utils import (
    cleanup_memory,
    compute_classification_metrics,
    count_parameters,
    get_device,
    load_config,
    save_best_checkpoint,
    save_json,
    set_seed,
    setup_logging,
)

logger = setup_logging("teacher")


class TextClassificationDataset(Dataset):
    """Pre-tokenized classification dataset carrying explicit row_id for alignment checks."""

    def __init__(
        self,
        rows: list[dict[str, Any]],
        tokenizer: Any,
        max_length: int,
    ) -> None:
        texts = [r["text"] for r in rows]
        encoded = tokenizer(
            texts,
            add_special_tokens=True,
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        self.input_ids: list[list[int]] = encoded["input_ids"]
        self.attention_mask: list[list[int]] = encoded["attention_mask"]
        self.labels: list[int] = [int(r["label"]) for r in rows]
        self.row_ids: list[int] = [int(r["row_id"]) for r in rows]

    def __len__(self) -> int:
        return len(self.row_ids)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "label": self.labels[idx],
            "row_id": self.row_ids[idx],
        }


def make_dynamic_collate_fn(pad_token_id: int):
    """Pad each batch only to its longest sequence (faster & lower RAM on MPS)."""

    def collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(item["input_ids"]) for item in batch)
        bsz = len(batch)
        input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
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

    return collate


def build_optimizer(
    model: torch.nn.Module,
    lr: float,
    weight_decay: float,
) -> torch.optim.AdamW:
    """Create AdamW optimizer excluding bias and LayerNorm weights from weight decay."""
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    decay_params = [
        p
        for n, p in model.named_parameters()
        if p.requires_grad and not any(k in n for k in no_decay)
    ]
    nodecay_params = [
        p for n, p in model.named_parameters() if p.requires_grad and any(k in n for k in no_decay)
    ]
    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(param_groups, lr=lr)


@torch.no_grad()
def predict_logits(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run eval inference returning (logits_f32, labels_i64, row_ids_i64)."""
    model.eval()
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_row_ids: list[np.ndarray] = []

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits_f32 = outputs.logits.detach().to(dtype=torch.float32).cpu().numpy()
        all_logits.append(logits_f32)
        all_labels.append(batch["label"].numpy())
        all_row_ids.append(batch["row_id"].numpy())

    return (
        np.concatenate(all_logits, axis=0).astype(np.float32),
        np.concatenate(all_labels, axis=0).astype(np.int64),
        np.concatenate(all_row_ids, axis=0).astype(np.int64),
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def train_and_cache_teacher(
    config_path: str | Path = "configs/base.yaml",
    teacher_ckpt: str | None = None,
    epochs_override: int | None = None,
) -> dict[str, Any]:
    """Fine-tune teacher (unless --teacher_ckpt is supplied) and cache FP32 logits."""
    cfg = load_config(config_path)
    seed = int(cfg["seed"])
    set_seed(seed)
    device = get_device()
    logger.info("Using device: %s", device)

    splits_dir = Path(cfg["paths"]["splits_dir"])
    logits_dir = Path(cfg["paths"]["teacher_logits_dir"])
    best_dir = Path(cfg["paths"]["models_dir"]) / "teacher"
    logits_dir.mkdir(parents=True, exist_ok=True)
    best_dir.parent.mkdir(parents=True, exist_ok=True)

    label_map = load_label_map(splits_dir)
    num_labels = int(label_map["num_labels"])
    id2label = {int(k): v for k, v in label_map["id2label"].items()}
    label2id = {k: int(v) for k, v in label_map["label2id"].items()}
    max_length = get_effective_max_length(cfg)

    train_rows = load_split(splits_dir, "train_inner")
    val_rows = load_split(splits_dir, "val")
    expected_train_ids = np.array([int(r["row_id"]) for r in train_rows], dtype=np.int64)
    expected_val_ids = np.array([int(r["row_id"]) for r in val_rows], dtype=np.int64)

    tcfg = cfg["teacher"]
    tokenizer_source = teacher_ckpt if teacher_ckpt else tcfg["model_name"]
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    collate_fn = make_dynamic_collate_fn(pad_id)

    train_ds = TextClassificationDataset(train_rows, tokenizer, max_length)
    val_ds = TextClassificationDataset(val_rows, tokenizer, max_length)

    eval_batch_size = int(tcfg["eval_batch_size"])
    val_loader = DataLoader(
        val_ds, batch_size=eval_batch_size, shuffle=False, collate_fn=collate_fn
    )

    history: list[dict[str, Any]] = []
    best_val_f1 = -1.0
    best_epoch = -1

    if teacher_ckpt is None:
        batch_size = int(tcfg["batch_size"])
        grad_accum = int(tcfg["grad_accum_steps"])
        epochs = int(epochs_override) if epochs_override is not None else int(tcfg["epochs"])
        lr = float(tcfg["lr"])
        weight_decay = float(tcfg["weight_decay"])
        warmup_ratio = float(tcfg["warmup_ratio"])
        max_grad_norm = float(tcfg["max_grad_norm"])

        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn
        )

        logger.info("Loading teacher model '%s' (num_labels=%d)...", tcfg["model_name"], num_labels)
        model = AutoModelForSequenceClassification.from_pretrained(
            tcfg["model_name"],
            num_labels=num_labels,
            id2label=id2label,
            label2id=label2id,
        )
        param_count = count_parameters(model)
        model.to(device)
        logger.info("Teacher parameter count: %s", f"{param_count:,}")

        optimizer = build_optimizer(model, lr=lr, weight_decay=weight_decay)
        steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
        total_steps = steps_per_epoch * epochs
        warmup_steps = int(total_steps * warmup_ratio)
        scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

        for epoch in range(1, epochs + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            running_loss = 0.0
            num_batches = len(train_loader)

            pbar = tqdm(train_loader, desc=f"Teacher Epoch {epoch}/{epochs}", leave=False)
            for step, batch in enumerate(pbar, start=1):
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["label"].to(device)

                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = F.cross_entropy(outputs.logits.to(dtype=torch.float32), labels)
                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"Non-finite teacher loss detected at epoch {epoch}, step {step}"
                    )

                scaled_loss = loss / grad_accum
                scaled_loss.backward()
                running_loss += float(loss.detach().cpu().item())

                if step % grad_accum == 0 or step == num_batches:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

            avg_train_loss = running_loss / num_batches
            val_logits, val_labels, _ = predict_logits(model, val_loader, device)
            val_preds = val_logits.argmax(axis=-1)
            val_metrics = compute_classification_metrics(val_labels, val_preds)

            epoch_info = {
                "epoch": epoch,
                "train_loss": round(avg_train_loss, 5),
                "val_accuracy": round(val_metrics["accuracy"], 5),
                "val_macro_f1": round(val_metrics["macro_f1"], 5),
            }
            history.append(epoch_info)
            logger.info(
                "Teacher Epoch %d/%d | loss=%.4f | val_acc=%.4f | val_macro_f1=%.4f",
                epoch,
                epochs,
                avg_train_loss,
                val_metrics["accuracy"],
                val_metrics["macro_f1"],
            )

            if val_metrics["macro_f1"] > best_val_f1:
                best_val_f1 = val_metrics["macro_f1"]
                best_epoch = epoch
                save_best_checkpoint(model, tokenizer, best_dir)
                logger.info(
                    "  -> New best teacher checkpoint saved to '%s' (F1=%.4f)",
                    best_dir,
                    best_val_f1,
                )

        del optimizer, scheduler, model, train_loader
        cleanup_memory()
        ckpt_to_cache = best_dir
    else:
        ckpt_to_cache = Path(teacher_ckpt)
        logger.info("Skipping fine-tuning; loading teacher checkpoint from '%s'.", ckpt_to_cache)

    # Load single best checkpoint in eval mode and cache FP32 logits deterministically
    logger.info("Caching FP32 teacher logits from '%s'...", ckpt_to_cache)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt_to_cache)
    param_count = count_parameters(model)
    model.to(device)

    train_eval_loader = DataLoader(
        train_ds, batch_size=eval_batch_size, shuffle=False, collate_fn=collate_fn
    )
    train_logits, train_labels, train_row_ids = predict_logits(model, train_eval_loader, device)
    val_logits, val_labels, val_row_ids = predict_logits(model, val_loader, device)

    # Strict row-ID & numeric integrity checks
    assert np.array_equal(train_row_ids, expected_train_ids), "train_inner row_id mismatch!"
    assert np.array_equal(val_row_ids, expected_val_ids), "val row_id mismatch!"
    assert train_logits.dtype == np.float32 and val_logits.dtype == np.float32
    assert np.isfinite(train_logits).all(), "Non-finite values in cached train_inner logits!"
    assert np.isfinite(val_logits).all(), "Non-finite values in cached val logits!"

    ti_logits_path = logits_dir / "train_inner_logits.npy"
    ti_ids_path = logits_dir / "train_inner_row_ids.npy"
    val_logits_path = logits_dir / "val_logits.npy"
    val_ids_path = logits_dir / "val_row_ids.npy"

    np.save(ti_logits_path, train_logits)
    np.save(ti_ids_path, train_row_ids)
    np.save(val_logits_path, val_logits)
    np.save(val_ids_path, val_row_ids)

    ti_metrics = compute_classification_metrics(train_labels, train_logits.argmax(axis=-1))
    val_metrics = compute_classification_metrics(val_labels, val_logits.argmax(axis=-1))

    metadata = {
        "teacher_model_name": tcfg["model_name"],
        "teacher_checkpoint": str(ckpt_to_cache),
        "param_count": param_count,
        "max_length": max_length,
        "best_epoch": best_epoch,
        "train_inner_accuracy": ti_metrics["accuracy"],
        "train_inner_macro_f1": ti_metrics["macro_f1"],
        "val_accuracy": val_metrics["accuracy"],
        "val_macro_f1": val_metrics["macro_f1"],
        "shapes": {
            "train_inner_logits": list(train_logits.shape),
            "val_logits": list(val_logits.shape),
        },
        "dtypes": {
            "train_inner_logits": str(train_logits.dtype),
            "val_logits": str(val_logits.dtype),
        },
        "sha256": {
            "train_inner_logits.npy": _sha256_file(ti_logits_path),
            "train_inner_row_ids.npy": _sha256_file(ti_ids_path),
            "val_logits.npy": _sha256_file(val_logits_path),
            "val_row_ids.npy": _sha256_file(val_ids_path),
        },
        "history": history,
    }
    save_json(metadata, logits_dir / "metadata.json")
    if teacher_ckpt is None:
        save_json(metadata, best_dir / "val_metrics.json")

    logger.info(
        "Cached logits: train_inner=%s (acc=%.4f), val=%s (acc=%.4f, macro_f1=%.4f).",
        train_logits.shape,
        ti_metrics["accuracy"],
        val_logits.shape,
        val_metrics["accuracy"],
        val_metrics["macro_f1"],
    )

    del model, train_eval_loader, val_loader
    cleanup_memory()
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: Fine-tune teacher & cache FP32 logits.")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--teacher_ckpt", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()
    train_and_cache_teacher(
        args.config, teacher_ckpt=args.teacher_ckpt, epochs_override=args.epochs
    )


if __name__ == "__main__":
    main()
