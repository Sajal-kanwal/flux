"""
Combined Loss Functions
=========================
Multi-task loss combining:
  1. Weighted CrossEntropy for direction classification (handles class imbalance)
  2. Huber loss for return regression (robust to outlier price moves)

Combined: L = alpha * CE + (1 - alpha) * Huber
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CombinedLoss(nn.Module):
    """Multi-task loss: classification + regression.
    
    Args:
        alpha: Weight for classification loss (default 0.6).
        class_weights: Optional tensor of per-class weights for CrossEntropy.
        huber_delta: Delta parameter for Huber loss (default 1.0).
    """

    def __init__(
        self,
        alpha: float = 0.6,
        class_weights: torch.Tensor = None,
        huber_delta: float = 1.0,
    ):
        super().__init__()
        self.alpha = alpha
        self.beta = 1.0 - alpha

        self.ce_loss = nn.CrossEntropyLoss(weight=class_weights)
        self.huber_loss = nn.SmoothL1Loss(beta=huber_delta)

    def forward(
        self,
        class_logits: torch.Tensor,
        class_targets: torch.Tensor,
        return_preds: torch.Tensor,
        return_targets: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        Args:
            class_logits: (batch, num_classes) raw logits
            class_targets: (batch,) integer labels
            return_preds: (batch, 1) predicted returns
            return_targets: (batch,) actual returns

        Returns:
            total_loss: scalar tensor
            loss_dict: breakdown of individual losses (for logging)
        """
        # Classification loss
        ce = self.ce_loss(class_logits, class_targets)

        # Regression loss
        return_preds = return_preds.squeeze(-1)
        huber = self.huber_loss(return_preds, return_targets)

        # Combined
        total = self.alpha * ce + self.beta * huber

        loss_dict = {
            "total_loss": total.item(),
            "ce_loss": ce.item(),
            "huber_loss": huber.item(),
        }

        return total, loss_dict


class ClassificationOnlyLoss(nn.Module):
    """Single-task classification loss (for baseline DeepLOB)."""

    def __init__(self, class_weights: torch.Tensor = None):
        super().__init__()
        self.ce_loss = nn.CrossEntropyLoss(weight=class_weights)

    def forward(
        self,
        class_logits: torch.Tensor,
        class_targets: torch.Tensor,
        **kwargs,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        ce = self.ce_loss(class_logits, class_targets)
        return ce, {"total_loss": ce.item(), "ce_loss": ce.item()}
