"""
DeepLOB — Faithful Reproduction of Zhang et al. (2019)
========================================================
Architecture: Raw LOB Input → CNN → Inception → LSTM → Softmax

Input shape: (batch, T=100, 40) — raw LOB features only.

CNN block: extracts spatial patterns across bid/ask pairs at each depth level.
Inception module: parallel convolutions at multiple temporal scales (1, 2, 4).
LSTM: captures temporal dependencies across the sequence.
Classification head: 3-class softmax for direction prediction.

Reference: https://arxiv.org/abs/1901.08272
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class InceptionModule(nn.Module):
    """Inception-style module with parallel convolutions at different scales."""

    def __init__(self, in_channels: int, out_channels: int = 32):
        super().__init__()
        # Three parallel paths with different kernel sizes
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=1, padding=0)
        self.conv2 = nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv3 = nn.Conv1d(in_channels, out_channels, kernel_size=5, padding=2)

        self.bn = nn.BatchNorm1d(out_channels * 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, channels, seq_len)
        Returns:
            (batch, out_channels * 3, seq_len)
        """
        out1 = self.conv1(x)
        out2 = self.conv2(x)
        out3 = self.conv3(x)
        out = torch.cat([out1, out2, out3], dim=1)
        out = self.bn(out)
        return F.leaky_relu(out, 0.01)


class DeepLOB(nn.Module):
    """DeepLOB model reproducing the Zhang et al. (2019) architecture.
    
    Pipeline:
        (batch, T, 40) → reshape to (batch, 1, T, 40)
        → Conv2D spatial → Conv2D temporal
        → Inception (multi-scale features)
        → LSTM (temporal dependencies)
        → Linear (classification head)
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
        self.input_features = input_features
        self.sequence_length = sequence_length

        # ===== CNN Block =====
        # Conv2D block: processes the (T, 40) LOB matrix
        # Kernel (1, 2) processes bid/ask pairs; stride (1, 2) halves feature dim
        self.conv1 = nn.Conv2d(1, cnn_filters, kernel_size=(1, 2), stride=(1, 2))
        self.bn1 = nn.BatchNorm2d(cnn_filters)

        # Kernel (4, 1) for temporal smoothing
        self.conv2 = nn.Conv2d(cnn_filters, cnn_filters, kernel_size=(4, 1), padding=(1, 0))
        self.bn2 = nn.BatchNorm2d(cnn_filters)

        # Second spatial conv to further reduce feature dimension
        self.conv3 = nn.Conv2d(cnn_filters, cnn_filters, kernel_size=(1, 2), stride=(1, 2))
        self.bn3 = nn.BatchNorm2d(cnn_filters)

        # ===== Compute the size after CNN =====
        # After conv1: features = 40/2 = 20, after conv3: features = 20/2 = 10
        cnn_out_features = 10
        cnn_out_channels = cnn_filters

        # ===== Inception Block =====
        # Reshape from (batch, C, T', F') to (batch, C*F', T') for 1D convs
        inception_in_channels = cnn_out_channels * cnn_out_features
        self.inception = InceptionModule(inception_in_channels, inception_out)

        # ===== LSTM Block =====
        lstm_input_size = inception_out * 3  # 3 branches in inception
        self.lstm = nn.LSTM(
            input_size=lstm_input_size,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0,
        )

        # ===== Classification Head =====
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(lstm_hidden, num_classes)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, T, input_features)

        Returns:
            logits: (batch, num_classes) — raw class logits
            lstm_hidden: (batch, lstm_hidden) — for multi-task extension
        """
        batch_size = x.size(0)

        # Reshape: (batch, T, F) → (batch, 1, T, F)
        x = x.unsqueeze(1)

        # CNN block
        x = F.leaky_relu(self.bn1(self.conv1(x)), 0.01)
        x = F.leaky_relu(self.bn2(self.conv2(x)), 0.01)
        x = F.leaky_relu(self.bn3(self.conv3(x)), 0.01)

        # Reshape for inception: (batch, C, T', F') → (batch, C*F', T')
        batch, channels, seq_len, features = x.shape
        x = x.permute(0, 1, 3, 2).contiguous()  # (batch, C, F', T')
        x = x.view(batch, channels * features, seq_len)  # (batch, C*F', T')

        # Inception
        x = self.inception(x)  # (batch, inception_out*3, T')

        # Transpose for LSTM: (batch, T', features)
        x = x.permute(0, 2, 1)

        # LSTM
        lstm_out, (h_n, _) = self.lstm(x)

        # Take final hidden state
        hidden = h_n[-1]  # (batch, lstm_hidden)

        # Classification
        hidden = self.dropout(hidden)
        logits = self.fc(hidden)

        return logits, hidden

    def count_parameters(self) -> int:
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
