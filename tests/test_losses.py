"""Unit tests for pure PyTorch DistillationLoss."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from src.losses import DistillationLoss


def test_alpha_zero_equals_cross_entropy() -> None:
    torch.manual_seed(0)
    student_logits = torch.randn(8, 77, requires_grad=True)
    teacher_logits = torch.randn(8, 77)
    labels = torch.randint(0, 77, (8,))

    loss_fn = DistillationLoss(alpha=0.0, temperature=4.0)
    loss_kd = loss_fn(student_logits, labels, teacher_logits)
    loss_ce = F.cross_entropy(student_logits.float(), labels)

    assert torch.allclose(loss_kd, loss_ce, atol=1e-6)


def test_alpha_one_matches_kl_t_squared() -> None:
    torch.manual_seed(1)
    student_logits = torch.randn(16, 77)
    teacher_logits = torch.randn(16, 77)
    labels = torch.randint(0, 77, (16,))
    temp = 3.5

    loss_fn = DistillationLoss(alpha=1.0, temperature=temp)
    actual = loss_fn(student_logits, labels, teacher_logits)
    expected = (
        F.kl_div(
            F.log_softmax(student_logits.float() / temp, dim=-1),
            F.softmax(teacher_logits.float() / temp, dim=-1),
            reduction="batchmean",
        )
        * (temp**2)
    )
    assert torch.allclose(actual, expected, atol=1e-6)


def test_temperature_scaling_and_finite_gradients() -> None:
    torch.manual_seed(2)
    student_logits = torch.randn(12, 77, requires_grad=True)
    teacher_logits = torch.randn(12, 77)
    labels = torch.randint(0, 77, (12,))

    loss_t1 = DistillationLoss(alpha=1.0, temperature=1.0)(student_logits, labels, teacher_logits)
    loss_t4 = DistillationLoss(alpha=1.0, temperature=4.0)(student_logits, labels, teacher_logits)
    assert torch.isfinite(loss_t1) and torch.isfinite(loss_t4)
    assert not torch.allclose(loss_t1, loss_t4)

    loss_mix = DistillationLoss(alpha=0.7, temperature=3.0)(student_logits, labels, teacher_logits)
    loss_mix.backward()
    assert student_logits.grad is not None
    assert torch.isfinite(student_logits.grad).all()
    assert student_logits.grad.abs().sum().item() > 0.0


def test_float32_numerical_stability_extreme_logits() -> None:
    student_logits = torch.tensor([[100.0, -100.0, 50.0], [-80.0, 90.0, 0.0]], requires_grad=True)
    teacher_logits = torch.tensor([[120.0, -120.0, 10.0], [-90.0, 110.0, -5.0]])
    labels = torch.tensor([0, 1])

    loss_fn = DistillationLoss(alpha=0.7, temperature=3.0)
    loss = loss_fn(student_logits.to(torch.float16), labels, teacher_logits.to(torch.float16))
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(student_logits.grad).all()


def test_invalid_hyperparameters_raise() -> None:
    with pytest.raises(ValueError):
        DistillationLoss(alpha=-0.1, temperature=2.0)
    with pytest.raises(ValueError):
        DistillationLoss(alpha=1.2, temperature=2.0)
    with pytest.raises(ValueError):
        DistillationLoss(alpha=0.5, temperature=0.0)
    with pytest.raises(ValueError):
        DistillationLoss(alpha=0.5, temperature=-1.0)
