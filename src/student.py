"""Stage 3: Train TinyBERT student (--mode hard | --mode distill) in an isolated process."""

from __future__ import annotations

import argparse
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
from src.losses import DistillationLoss
from src.teacher import build_optimizer, make_dynamic_collate_fn, predict_logits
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

logger = setup_logging("student")


class DistillationDataset(Dataset):
    """Dataset coupling each input directly to its cached teacher logits (shuffle-safe)."""

    def __init__(
        self,
        rows: list[dict[str, Any]],
        tokenizer: Any,
        max_length: int,
        teacher_logits: np.ndarray | None = None,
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
        if teacher_logits is not None:
            if len(teacher_logits) != len(self.row_ids):
                raise ValueError(
                    f"teacher_logits length ({len(teacher_logits)}) != rows ({len(self.row_ids)})"
                )
            self.teacher_logits: np.ndarray | None = teacher_logits.astype(np.float32, copy=False)
        else:
            self.teacher_logits = None

    def __len__(self) -> int:
        return len(self.row_ids)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item: dict[str, Any] = {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "label": self.labels[idx],
            "row_id": self.row_ids[idx],
        }
        if self.teacher_logits is not None:
            item["teacher_logits"] = torch.from_numpy(self.teacher_logits[idx])
        return item


def _load_aligned_teacher_logits(
    logits_dir: Path,
    split_name: str,
    expected_row_ids: np.ndarray,
) -> np.ndarray:
    logits_path = logits_dir / f"{split_name}_logits.npy"
    ids_path = logits_dir / f"{split_name}_row_ids.npy"
    if not logits_path.exists() or not ids_path.exists():
        raise FileNotFoundError(
            f"Missing cached teacher logits for '{split_name}' in '{logits_dir}'. "
            "Run Stage 2 first."
        )
    logits = np.load(logits_path).astype(np.float32)
    row_ids = np.load(ids_path).astype(np.int64)
    if not np.array_equal(row_ids, expected_row_ids):
        raise RuntimeError(
            f"Row-ID misalignment detected for cached '{split_name}' teacher logits!"
        )
    if not np.isfinite(logits).all():
        raise RuntimeError(f"Non-finite values in cached '{split_name}' teacher logits!")
    return logits


def _load_student_model_and_tokenizer(
    model_name: str,
    fallback_model_name: str,
    num_labels: int,
    id2label: dict[int, str],
    label2id: dict[str, int],
) -> tuple[Any, Any, str]:
    """Load primary student model safely (preferring safetensors if legacy .bin is blocked)."""
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels,
            id2label=id2label,
            label2id=label2id,
        )
        return model, tokenizer, model_name
    except Exception as exc:
        logger.warning(
            "Standard load for '%s' failed (%s); attempting safe safetensors revision.",
            model_name,
            exc,
        )
        try:
            from huggingface_hub import hf_hub_download
            from safetensors.torch import load_file
            from transformers import AutoConfig

            tokenizer = AutoTokenizer.from_pretrained(model_name)
            config = AutoConfig.from_pretrained(
                model_name,
                num_labels=num_labels,
                id2label=id2label,
                label2id=label2id,
            )
            sf_path = hf_hub_download(
                repo_id=model_name,
                filename="model.safetensors",
                revision="refs/pr/3",
            )
            model = AutoModelForSequenceClassification.from_config(config)
            model.load_state_dict(load_file(sf_path), strict=False)
            logger.info("Loaded '%s' safely via model.safetensors (refs/pr/3).", model_name)
            return model, tokenizer, model_name
        except Exception as exc2:
            logger.warning(
                "Safetensors load for '%s' failed (%s). Falling back to '%s'.",
                model_name,
                exc2,
                fallback_model_name,
            )
            tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
            model = AutoModelForSequenceClassification.from_pretrained(
                fallback_model_name,
                num_labels=num_labels,
                id2label=id2label,
                label2id=label2id,
            )
            return model, tokenizer, fallback_model_name


def _compute_val_fidelity(
    student_logits: np.ndarray,
    teacher_logits: np.ndarray,
    temperature: float,
) -> dict[str, float]:
    s_t = torch.from_numpy(student_logits).to(dtype=torch.float32)
    t_t = torch.from_numpy(teacher_logits).to(dtype=torch.float32)
    top1_agreement = float(
        (student_logits.argmax(axis=-1) == teacher_logits.argmax(axis=-1)).mean()
    )
    kl = float(
        F.kl_div(
            F.log_softmax(s_t / temperature, dim=-1),
            F.softmax(t_t / temperature, dim=-1),
            reduction="batchmean",
        ).item()
    )
    return {"val_teacher_agreement": top1_agreement, "val_kl_div": kl}


def train_student(
    config_path: str | Path = "configs/base.yaml",
    mode: str = "distill",
    epochs_override: int | None = None,
    lr_override: float | None = None,
    temperature_override: float | None = None,
    alpha_override: float | None = None,
) -> dict[str, Any]:
    """Train student model on hard labels ('hard') or via offline distillation ('distill')."""
    if mode not in {"hard", "distill"}:
        raise ValueError(f"mode must be 'hard' or 'distill', got {mode!r}")

    cfg = load_config(config_path)
    seed = int(cfg["seed"])
    set_seed(seed)
    device = get_device()
    logger.info("Stage 3 student training | mode=%s | device=%s", mode, device)

    splits_dir = Path(cfg["paths"]["splits_dir"])
    logits_dir = Path(cfg["paths"]["teacher_logits_dir"])
    save_dir = Path(cfg["paths"]["models_dir"]) / f"student_{mode}"
    save_dir.parent.mkdir(parents=True, exist_ok=True)

    label_map = load_label_map(splits_dir)
    num_labels = int(label_map["num_labels"])
    id2label = {int(k): v for k, v in label_map["id2label"].items()}
    label2id = {k: int(v) for k, v in label_map["label2id"].items()}
    max_length = get_effective_max_length(cfg)

    train_rows = load_split(splits_dir, "train_inner")
    val_rows = load_split(splits_dir, "val")
    expected_train_ids = np.array([int(r["row_id"]) for r in train_rows], dtype=np.int64)
    expected_val_ids = np.array([int(r["row_id"]) for r in val_rows], dtype=np.int64)

    scfg = cfg["student"]
    batch_size = int(scfg["batch_size"])
    eval_batch_size = int(scfg["eval_batch_size"])
    default_epochs = int(scfg["epochs_hard"]) if mode == "hard" else int(scfg["epochs_distill"])
    epochs = int(epochs_override) if epochs_override is not None else default_epochs
    lr = float(lr_override) if lr_override is not None else float(scfg["lr"])
    weight_decay = float(scfg["weight_decay"])
    warmup_ratio = float(scfg["warmup_ratio"])
    max_grad_norm = float(scfg["max_grad_norm"])

    if mode == "distill":
        temperature = (
            float(temperature_override)
            if temperature_override is not None
            else float(scfg["temperature"])
        )
        alpha = float(alpha_override) if alpha_override is not None else float(scfg["alpha"])
        train_teacher_logits = _load_aligned_teacher_logits(
            logits_dir, "train_inner", expected_train_ids
        )
        val_teacher_logits = _load_aligned_teacher_logits(logits_dir, "val", expected_val_ids)
        logger.info(
            "Verified aligned teacher logits: train_inner=%s, val=%s | T=%.2f, alpha=%.2f",
            train_teacher_logits.shape,
            val_teacher_logits.shape,
            temperature,
            alpha,
        )
        criterion = DistillationLoss(alpha=alpha, temperature=temperature)
    else:
        temperature = 1.0
        alpha = 0.0
        train_teacher_logits = None
        val_teacher_logits = None
        if (logits_dir / "val_logits.npy").exists() and (logits_dir / "val_row_ids.npy").exists():
            val_teacher_logits = _load_aligned_teacher_logits(logits_dir, "val", expected_val_ids)
        criterion = DistillationLoss(alpha=0.0, temperature=1.0)

    model, tokenizer, actual_model_name = _load_student_model_and_tokenizer(
        model_name=scfg["model_name"],
        fallback_model_name=scfg["fallback_model_name"],
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
    )
    param_count = count_parameters(model)
    model.to(device)
    logger.info("Loaded student '%s' (%s params).", actual_model_name, f"{param_count:,}")

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    collate_fn = make_dynamic_collate_fn(pad_id)

    train_ds = DistillationDataset(train_rows, tokenizer, max_length, train_teacher_logits)
    val_ds = DistillationDataset(val_rows, tokenizer, max_length, teacher_logits=None)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(
        val_ds, batch_size=eval_batch_size, shuffle=False, collate_fn=collate_fn
    )

    optimizer = build_optimizer(model, lr=lr, weight_decay=weight_decay)
    total_steps = math.ceil(len(train_loader)) * epochs
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    best_val_f1 = -1.0
    best_epoch = -1
    best_val_summary: dict[str, Any] = {}
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Student({mode}) Epoch {epoch}/{epochs}", leave=False)

        for step, batch in enumerate(pbar, start=1):
            optimizer.zero_grad(set_to_none=True)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)
            t_logits = (
                batch["teacher_logits"].to(device) if "teacher_logits" in batch else None
            )

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(outputs.logits, labels, t_logits)
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite student({mode}) loss detected at epoch {epoch}, step {step}"
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.detach().cpu().item())

        avg_loss = running_loss / len(train_loader)
        val_logits, val_labels, _ = predict_logits(model, val_loader, device)
        val_metrics = compute_classification_metrics(val_labels, val_logits.argmax(axis=-1))

        epoch_info: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": round(avg_loss, 5),
            "val_accuracy": round(val_metrics["accuracy"], 5),
            "val_macro_f1": round(val_metrics["macro_f1"], 5),
        }
        if val_teacher_logits is not None:
            fidelity = _compute_val_fidelity(
                val_logits, val_teacher_logits, temperature=temperature
            )
            epoch_info["val_teacher_agreement"] = round(fidelity["val_teacher_agreement"], 5)
            epoch_info["val_kl_div"] = round(fidelity["val_kl_div"], 5)
        history.append(epoch_info)

        extra = ""
        if "val_teacher_agreement" in epoch_info:
            extra = (
                f" | teacher_agree={epoch_info['val_teacher_agreement']:.4f}"
                f" | kl={epoch_info['val_kl_div']:.4f}"
            )
        logger.info(
            "Student(%s) Epoch %d/%d | loss=%.4f | val_acc=%.4f | val_macro_f1=%.4f%s",
            mode,
            epoch,
            epochs,
            avg_loss,
            val_metrics["accuracy"],
            val_metrics["macro_f1"],
            extra,
        )

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            best_val_summary = dict(epoch_info)
            save_best_checkpoint(model, tokenizer, save_dir)
            logger.info(
                "  -> New best student(%s) checkpoint saved to '%s' (F1=%.4f)",
                mode,
                save_dir,
                best_val_f1,
            )

    result = {
        "mode": mode,
        "model_name": actual_model_name,
        "param_count": param_count,
        "max_length": max_length,
        "epochs": epochs,
        "lr": lr,
        "temperature": temperature,
        "alpha": alpha,
        "best_epoch": best_epoch,
        "val_accuracy": best_val_summary["val_accuracy"],
        "val_macro_f1": best_val_summary["val_macro_f1"],
        "val_teacher_agreement": best_val_summary.get("val_teacher_agreement"),
        "val_kl_div": best_val_summary.get("val_kl_div"),
        "history": history,
    }
    save_json(result, save_dir / "val_metrics.json")

    del optimizer, scheduler, model, train_loader, val_loader
    cleanup_memory()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3: Train TinyBERT student.")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--mode", type=str, choices=["hard", "distill"], required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    args = parser.parse_args()
    train_student(
        config_path=args.config,
        mode=args.mode,
        epochs_override=args.epochs,
        lr_override=args.lr,
        temperature_override=args.temperature,
        alpha_override=args.alpha,
    )


if __name__ == "__main__":
    main()
