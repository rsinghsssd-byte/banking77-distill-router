"""Stage 2: Fine-tune BERT-base teacher and cache aligned float32 logits."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from src.data import get_max_length, load_label_map, load_split
from src.engine import DynamicPadCollator, IntentDataset, build_adamw, collect_logits, sha256_file
from src.utils import (
    classification_metrics,
    cleanup_memory,
    count_parameters,
    get_device,
    get_logger,
    load_config,
    save_checkpoint,
    set_seed,
    write_json,
)

log = get_logger("teacher")


def _train_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    device: torch.device,
    grad_accum: int,
    max_grad_norm: float,
    desc: str,
) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    n_batches = len(loader)

    for step, batch in enumerate(tqdm(loader, desc=desc, leave=False), start=1):
        out = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
        )
        loss = F.cross_entropy(out.logits.to(dtype=torch.float32), batch["label"].to(device))
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite teacher loss at step {step}")

        (loss / grad_accum).backward()
        total_loss += float(loss.detach().cpu().item())

        if step % grad_accum == 0 or step == n_batches:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

    return total_loss / n_batches


def _fit_teacher(
    model_name: str,
    num_labels: int,
    id2label: dict[int, str],
    label2id: dict[str, int],
    train_ds: IntentDataset,
    val_loader: DataLoader,
    tokenizer: Any,
    collate: DynamicPadCollator,
    save_dir: Path,
    tcfg: dict[str, Any],
    epochs: int,
    device: torch.device,
) -> tuple[int, list[dict[str, Any]]]:
    train_loader = DataLoader(
        train_ds, batch_size=int(tcfg["batch_size"]), shuffle=True, collate_fn=collate
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=num_labels, id2label=id2label, label2id=label2id
    ).to(device)
    log.info("teacher=%s params=%s device=%s", model_name, f"{count_parameters(model):,}", device)

    grad_accum = int(tcfg["grad_accum_steps"])
    optimizer = build_adamw(model, float(tcfg["lr"]), float(tcfg["weight_decay"]))
    total_steps = math.ceil(len(train_loader) / grad_accum) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(total_steps * float(tcfg["warmup_ratio"])), total_steps
    )

    best_f1, best_epoch = -1.0, -1
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        avg_loss = _train_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            device,
            grad_accum,
            float(tcfg["max_grad_norm"]),
            desc=f"teacher {epoch}/{epochs}",
        )
        val_logits, val_labels, _ = collect_logits(model, val_loader, device)
        metrics = classification_metrics(val_labels, val_logits.argmax(axis=-1))
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_loss, 5),
                "val_accuracy": round(metrics["accuracy"], 5),
                "val_macro_f1": round(metrics["macro_f1"], 5),
            }
        )
        marker = ""
        if metrics["macro_f1"] > best_f1:
            best_f1, best_epoch = metrics["macro_f1"], epoch
            save_checkpoint(model, tokenizer, save_dir)
            marker = " [best]"
        log.info(
            "epoch=%d/%d loss=%.4f val_acc=%.4f val_f1=%.4f%s",
            epoch,
            epochs,
            avg_loss,
            metrics["accuracy"],
            metrics["macro_f1"],
            marker,
        )

    del optimizer, scheduler, model, train_loader
    cleanup_memory()
    return best_epoch, history


def _cache_logits(
    ckpt_dir: Path,
    train_ds: IntentDataset,
    val_loader: DataLoader,
    expected_train_ids: np.ndarray,
    expected_val_ids: np.ndarray,
    collate: DynamicPadCollator,
    eval_batch_size: int,
    logits_dir: Path,
    device: torch.device,
) -> tuple[int, dict[str, float], dict[str, float], dict[str, Any]]:
    model = AutoModelForSequenceClassification.from_pretrained(ckpt_dir).to(device)
    param_count = count_parameters(model)

    train_loader = DataLoader(
        train_ds, batch_size=eval_batch_size, shuffle=False, collate_fn=collate
    )
    train_logits, train_labels, train_ids = collect_logits(model, train_loader, device)
    val_logits, val_labels, val_ids = collect_logits(model, val_loader, device)

    if not np.array_equal(train_ids, expected_train_ids):
        raise RuntimeError("train_inner row_id mismatch while caching teacher logits")
    if not np.array_equal(val_ids, expected_val_ids):
        raise RuntimeError("val row_id mismatch while caching teacher logits")
    if not (np.isfinite(train_logits).all() and np.isfinite(val_logits).all()):
        raise RuntimeError("non-finite values detected in teacher logits")

    paths = {
        "train_inner_logits.npy": (logits_dir / "train_inner_logits.npy", train_logits),
        "train_inner_row_ids.npy": (logits_dir / "train_inner_row_ids.npy", train_ids),
        "val_logits.npy": (logits_dir / "val_logits.npy", val_logits),
        "val_row_ids.npy": (logits_dir / "val_row_ids.npy", val_ids),
    }
    for path, array in paths.values():
        np.save(path, array)

    cache_info = {
        "shapes": {
            "train_inner_logits": list(train_logits.shape),
            "val_logits": list(val_logits.shape),
        },
        "dtypes": {
            "train_inner_logits": str(train_logits.dtype),
            "val_logits": str(val_logits.dtype),
        },
        "sha256": {name: sha256_file(path) for name, (path, _) in paths.items()},
    }
    train_metrics = classification_metrics(train_labels, train_logits.argmax(axis=-1))
    val_metrics = classification_metrics(val_labels, val_logits.argmax(axis=-1))

    del model, train_loader
    cleanup_memory()
    return param_count, train_metrics, val_metrics, cache_info


def run_teacher(
    config_path: str | Path = "configs/base.yaml",
    teacher_ckpt: str | None = None,
    epochs_override: int | None = None,
) -> dict[str, Any]:
    cfg = load_config(config_path)
    set_seed(int(cfg["seed"]))
    device = get_device()

    splits_dir = Path(cfg["paths"]["splits_dir"])
    logits_dir = Path(cfg["paths"]["teacher_logits_dir"])
    best_dir = Path(cfg["paths"]["models_dir"]) / "teacher"
    logits_dir.mkdir(parents=True, exist_ok=True)
    best_dir.parent.mkdir(parents=True, exist_ok=True)

    label_map = load_label_map(splits_dir)
    id2label = {int(k): v for k, v in label_map["id2label"].items()}
    label2id = {k: int(v) for k, v in label_map["label2id"].items()}
    max_length = get_max_length(cfg)

    train_rows = load_split(splits_dir, "train_inner")
    val_rows = load_split(splits_dir, "val")
    expected_train_ids = np.array([int(r["row_id"]) for r in train_rows], dtype=np.int64)
    expected_val_ids = np.array([int(r["row_id"]) for r in val_rows], dtype=np.int64)

    tcfg = cfg["teacher"]
    tok_src = teacher_ckpt or tcfg["model_name"]
    tokenizer = AutoTokenizer.from_pretrained(tok_src)
    collate = DynamicPadCollator(
        tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    )

    train_ds = IntentDataset(train_rows, tokenizer, max_length)
    val_ds = IntentDataset(val_rows, tokenizer, max_length)
    eval_bsz = int(tcfg["eval_batch_size"])
    val_loader = DataLoader(val_ds, batch_size=eval_bsz, shuffle=False, collate_fn=collate)

    if teacher_ckpt is None:
        epochs = int(epochs_override) if epochs_override is not None else int(tcfg["epochs"])
        best_epoch, history = _fit_teacher(
            tcfg["model_name"],
            int(label_map["num_labels"]),
            id2label,
            label2id,
            train_ds,
            val_loader,
            tokenizer,
            collate,
            best_dir,
            tcfg,
            epochs,
            device,
        )
        ckpt_dir = best_dir
    else:
        best_epoch, history, ckpt_dir = -1, [], Path(teacher_ckpt)
        log.info("skipping training; caching logits from %s", ckpt_dir)

    param_count, ti_metrics, val_metrics, cache_info = _cache_logits(
        ckpt_dir,
        train_ds,
        val_loader,
        expected_train_ids,
        expected_val_ids,
        collate,
        eval_bsz,
        logits_dir,
        device,
    )
    metadata = {
        "teacher_model_name": tcfg["model_name"],
        "teacher_checkpoint": str(ckpt_dir),
        "param_count": param_count,
        "max_length": max_length,
        "best_epoch": best_epoch,
        "train_inner_accuracy": ti_metrics["accuracy"],
        "train_inner_macro_f1": ti_metrics["macro_f1"],
        "val_accuracy": val_metrics["accuracy"],
        "val_macro_f1": val_metrics["macro_f1"],
        **cache_info,
        "history": history,
    }
    write_json(metadata, logits_dir / "metadata.json")
    if teacher_ckpt is None:
        write_json(metadata, best_dir / "val_metrics.json")

    log.info(
        "cached logits train_acc=%.4f val_acc=%.4f val_f1=%.4f",
        ti_metrics["accuracy"],
        val_metrics["accuracy"],
        val_metrics["macro_f1"],
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: Fine-tune teacher and cache logits.")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--teacher_ckpt", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()
    run_teacher(args.config, teacher_ckpt=args.teacher_ckpt, epochs_override=args.epochs)


if __name__ == "__main__":
    main()
