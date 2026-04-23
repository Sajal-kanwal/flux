"""
DeepLOB-MT — Multi-Task Extension
====================================
Extends DeepLOB with a regression head for return magnitude prediction.

Two outputs:
  1. Classification logits (3-class: up/flat/down)
  2. Return prediction (scalar: magnitude of price change)

This is ablation row 1: does multi-task learning help directional accuracy?
"""

import torch
import torch.nn as nn

from models.deeplob import DeepLOB


class DeepLOBMultiTask(nn.Module):
    """DeepLOB with dual classification + regression heads.
    
    Uses the base DeepLOB's LSTM hidden state and adds a separate
    regression head for return magnitude prediction.
    """

    def __init__(
        self,
        input_features: int = 40,
        sequence_length: int = 100,
        cnn_filters: int = 32,
        inception_out: int = 32,
        lstm_hidden: int = 64,
        lstm_layers: int = 1,
        num_classes: int = 3,
        dropout: float = 0.2,
    ):
        super().__init__()

        # Base DeepLOB (classification head included)
        self.base = DeepLOB(
            input_features=input_features,
            sequence_length=sequence_length,
            cnn_filters=cnn_filters,
            inception_out=inception_out,
            lstm_hidden=lstm_hidden,
            lstm_layers=lstm_layers,
            num_classes=num_classes,
            dropout=dropout,
        )

        # Regression head (separate from classification)
        self.regression_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, T, input_features)

        Returns:
            class_logits: (batch, num_classes)
            return_pred: (batch, 1) — predicted return magnitude
        """
        # Get classification logits and shared hidden state
        class_logits, hidden = self.base(x)

        # Regression head on same hidden state
        return_pred = self.regression_head(hidden)

        return class_logits, return_pred

    def count_parameters(self) -> int:
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
