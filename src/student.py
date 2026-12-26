"""Stage 3: Train TinyBERT student (--mode hard | --mode distill) in isolation."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from src.data import get_max_length, load_label_map, load_split
from src.engine import (
    DynamicPadCollator,
    IntentDataset,
    build_adamw,
    collect_logits,
    load_classifier,
)
from src.losses import DistillationLoss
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

log = get_logger("student")


def _load_teacher_logits(logits_dir: Path, split: str, expected_ids: np.ndarray) -> np.ndarray:
    logits_path = logits_dir / f"{split}_logits.npy"
    ids_path = logits_dir / f"{split}_row_ids.npy"
    if not logits_path.exists() or not ids_path.exists():
        raise FileNotFoundError(f"missing cached teacher logits for '{split}' in {logits_dir}")

    logits = np.load(logits_path).astype(np.float32)
    row_ids = np.load(ids_path).astype(np.int64)
    if not np.array_equal(row_ids, expected_ids):
        raise RuntimeError(f"row_id misalignment for cached '{split}' teacher logits")
    if not np.isfinite(logits).all():
        raise RuntimeError(f"non-finite values in cached '{split}' teacher logits")
    return logits


def _val_fidelity(
    student_logits: np.ndarray,
    teacher_logits: np.ndarray,
    temperature: float,
) -> dict[str, float]:
    s_t = torch.from_numpy(student_logits).to(dtype=torch.float32)
    t_t = torch.from_numpy(teacher_logits).to(dtype=torch.float32)
    agree = float((student_logits.argmax(axis=-1) == teacher_logits.argmax(axis=-1)).mean())
    kl = float(
        F.kl_div(
            F.log_softmax(s_t / temperature, dim=-1),
            F.softmax(t_t / temperature, dim=-1),
            reduction="batchmean",
        ).item()
    )
    return {"val_teacher_agreement": agree, "val_kl_div": kl}


def _train_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: DistillationLoss,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    device: torch.device,
    max_grad_norm: float,
    desc: str,
) -> float:
    model.train()
    total_loss = 0.0
    for step, batch in enumerate(tqdm(loader, desc=desc, leave=False), start=1):
        optimizer.zero_grad(set_to_none=True)
        out = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
        )
        t_logits = batch["teacher_logits"].to(device) if "teacher_logits" in batch else None
        loss = criterion(out.logits, batch["label"].to(device), t_logits)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite student loss at step {step}")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        scheduler.step()
        total_loss += float(loss.detach().cpu().item())

    return total_loss / len(loader)


def train_student(
    config_path: str | Path = "configs/base.yaml",
    mode: str = "distill",
    epochs_override: int | None = None,
    lr_override: float | None = None,
    temperature_override: float | None = None,
    alpha_override: float | None = None,
) -> dict[str, Any]:
    if mode not in {"hard", "distill"}:
        raise ValueError(f"mode must be 'hard' or 'distill', got {mode!r}")

    cfg = load_config(config_path)
    set_seed(int(cfg["seed"]))
    device = get_device()

    splits_dir = Path(cfg["paths"]["splits_dir"])
    logits_dir = Path(cfg["paths"]["teacher_logits_dir"])
    save_dir = Path(cfg["paths"]["models_dir"]) / f"student_{mode}"
    save_dir.parent.mkdir(parents=True, exist_ok=True)

    label_map = load_label_map(splits_dir)
    id2label = {int(k): v for k, v in label_map["id2label"].items()}
    label2id = {k: int(v) for k, v in label_map["label2id"].items()}
    max_length = get_max_length(cfg)

    train_rows = load_split(splits_dir, "train_inner")
    val_rows = load_split(splits_dir, "val")
    train_ids = np.array([int(r["row_id"]) for r in train_rows], dtype=np.int64)
    val_ids = np.array([int(r["row_id"]) for r in val_rows], dtype=np.int64)

    scfg = cfg["student"]
    default_epochs = int(scfg["epochs_hard"] if mode == "hard" else scfg["epochs_distill"])
    epochs = int(epochs_override) if epochs_override is not None else default_epochs
    lr = float(lr_override) if lr_override is not None else float(scfg["lr"])

    if mode == "distill":
        temperature = float(
            temperature_override if temperature_override is not None else scfg["temperature"]
        )
        alpha = float(alpha_override if alpha_override is not None else scfg["alpha"])
        train_t_logits = _load_teacher_logits(logits_dir, "train_inner", train_ids)
        val_t_logits = _load_teacher_logits(logits_dir, "val", val_ids)
        criterion = DistillationLoss(alpha=alpha, temperature=temperature)
    else:
        temperature, alpha = 1.0, 0.0
        train_t_logits = None
        val_t_logits = (
            _load_teacher_logits(logits_dir, "val", val_ids)
            if (logits_dir / "val_logits.npy").exists()
            else None
        )
        criterion = DistillationLoss(alpha=0.0, temperature=1.0)

    model, tokenizer = load_classifier(
        scfg["model_name"], int(label_map["num_labels"]), id2label, label2id
    )
    param_count = count_parameters(model)
    model.to(device)
    log.info(
        "mode=%s model=%s params=%s device=%s T=%.1f alpha=%.2f",
        mode,
        scfg["model_name"],
        f"{param_count:,}",
        device,
        temperature,
        alpha,
    )

    collate = DynamicPadCollator(
        tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    )
    train_ds = IntentDataset(train_rows, tokenizer, max_length, train_t_logits)
    val_ds = IntentDataset(val_rows, tokenizer, max_length)
    train_loader = DataLoader(
        train_ds, batch_size=int(scfg["batch_size"]), shuffle=True, collate_fn=collate
    )
    val_loader = DataLoader(
        val_ds, batch_size=int(scfg["eval_batch_size"]), shuffle=False, collate_fn=collate
    )

    optimizer = build_adamw(model, lr=lr, weight_decay=float(scfg["weight_decay"]))
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(total_steps * float(scfg["warmup_ratio"])), total_steps
    )

    best_f1, best_epoch = -1.0, -1
    best_summary: dict[str, Any] = {}
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        avg_loss = _train_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scheduler,
            device,
            float(scfg["max_grad_norm"]),
            desc=f"student({mode}) {epoch}/{epochs}",
        )
        val_logits, val_labels, _ = collect_logits(model, val_loader, device)
        metrics = classification_metrics(val_labels, val_logits.argmax(axis=-1))

        entry: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": round(avg_loss, 5),
            "val_accuracy": round(metrics["accuracy"], 5),
            "val_macro_f1": round(metrics["macro_f1"], 5),
        }
        extra = ""
        if val_t_logits is not None:
            fidelity = _val_fidelity(val_logits, val_t_logits, temperature)
            entry["val_teacher_agreement"] = round(fidelity["val_teacher_agreement"], 5)
            entry["val_kl_div"] = round(fidelity["val_kl_div"], 5)
            extra = f" agree={entry['val_teacher_agreement']:.4f} kl={entry['val_kl_div']:.4f}"
        history.append(entry)

        marker = ""
        if metrics["macro_f1"] > best_f1:
            best_f1, best_epoch, best_summary = metrics["macro_f1"], epoch, dict(entry)
            save_checkpoint(model, tokenizer, save_dir)
            marker = " [best]"
        log.info(
            "epoch=%d/%d loss=%.4f val_acc=%.4f val_f1=%.4f%s%s",
            epoch,
            epochs,
            avg_loss,
            metrics["accuracy"],
            metrics["macro_f1"],
            extra,
            marker,
        )

    result = {
        "mode": mode,
        "model_name": scfg["model_name"],
        "param_count": param_count,
        "max_length": max_length,
        "epochs": epochs,
        "lr": lr,
        "temperature": temperature,
        "alpha": alpha,
        "best_epoch": best_epoch,
        "val_accuracy": best_summary["val_accuracy"],
        "val_macro_f1": best_summary["val_macro_f1"],
        "val_teacher_agreement": best_summary.get("val_teacher_agreement"),
        "val_kl_div": best_summary.get("val_kl_div"),
        "history": history,
    }
    write_json(result, save_dir / "val_metrics.json")

    del optimizer, scheduler, model, train_loader, val_loader
    cleanup_memory()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3: Train TinyBERT student.")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--mode", choices=["hard", "distill"], required=True)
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
