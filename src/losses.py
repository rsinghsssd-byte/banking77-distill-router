"""Pure PyTorch knowledge distillation loss (CE + T^2 * KL) safe for MPS float32."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DistillationLoss(nn.Module):
    """Combined hard-label cross-entropy and soft-label KL divergence loss.

    Computes all softmax, log_softmax, and KL operations strictly in float32
    for Apple Silicon MPS numeric safety (never float64).
    """

    def __init__(self, alpha: float = 0.7, temperature: float = 3.0) -> None:
        super().__init__()
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0.0, got {temperature}")
        self.alpha = float(alpha)
        self.temperature = float(temperature)

    def forward(
        self,
        student_logits: torch.Tensor,
        labels: torch.Tensor,
        teacher_logits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute distillation loss.

        Args:
            student_logits: Tensor of shape (batch_size, num_classes).
            labels: Long tensor of shape (batch_size,).
            teacher_logits: Optional tensor of shape (batch_size, num_classes).

        Returns:
            Scalar float32 loss tensor.
        """
        student_f32 = student_logits.to(dtype=torch.float32)
        ce_loss = F.cross_entropy(student_f32, labels)

        if self.alpha == 0.0 or teacher_logits is None:
            return ce_loss

        teacher_f32 = teacher_logits.detach().to(dtype=torch.float32)
        temp = self.temperature
        log_probs_s = F.log_softmax(student_f32 / temp, dim=-1)
        probs_t = F.softmax(teacher_f32 / temp, dim=-1)
        kd_loss = F.kl_div(log_probs_s, probs_t, reduction="batchmean") * (temp**2)

        return (1.0 - self.alpha) * ce_loss + self.alpha * kd_loss
