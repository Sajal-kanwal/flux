"""
Learnable Positional Encoding
================================
Unlike NLP where sinusoidal encodings work well (language has natural periodicity),
market data has NO natural periodicity. Price patterns don't repeat at fixed intervals.

Therefore we use learnable positional embeddings — the model discovers which
temporal positions matter through backpropagation.
"""

import torch
import torch.nn as nn


class LearnablePositionalEncoding(nn.Module):
    """Learnable positional encoding for time series without natural periodicity.
    
    Creates a trainable embedding matrix of shape (max_len, d_model).
    """

    def __init__(self, d_model: int = 64, max_len: int = 500, dropout: float = 0.1):
        """
        Args:
            d_model: Model dimension.
            max_len: Maximum sequence length supported.
            dropout: Dropout rate.
        """
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        # Learnable positional embeddings
        self.pos_embedding = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model)
        Returns:
            (batch, seq_len, d_model) — input + positional encoding
        """
        seq_len = x.size(1)
        x = x + self.pos_embedding[:, :seq_len, :]
        return self.dropout(x)
