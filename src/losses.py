"""Knowledge distillation loss (hard CE + T^2-scaled forward KL)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DistillationLoss(nn.Module):
    """Combines hard-label CE with soft-label forward KL divergence in float32."""

    def __init__(self, alpha: float = 0.7, temperature: float = 3.0) -> None:
        super().__init__()
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        self.alpha = float(alpha)
        self.temperature = float(temperature)

    def forward(
        self,
        student_logits: torch.Tensor,
        labels: torch.Tensor,
        teacher_logits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Force float32: MPS does not support float64 and fp16 softmax can overflow.
        s_logits = student_logits.to(dtype=torch.float32)
        ce = F.cross_entropy(s_logits, labels)
        if self.alpha == 0.0 or teacher_logits is None:
            return ce

        t_logits = teacher_logits.detach().to(dtype=torch.float32)
        temp = self.temperature
        # batchmean divides by batch size only; mean would divide by batch_size * num_classes.
        kl = F.kl_div(
            F.log_softmax(s_logits / temp, dim=-1),
            F.softmax(t_logits / temp, dim=-1),
            reduction="batchmean",
        )
        return (1.0 - self.alpha) * ce + self.alpha * (temp**2) * kl
