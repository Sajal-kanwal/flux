"""
Gated Residual Network (GRN)
==============================
Wraps each major block in the Transformer architecture.

Architecture: Linear → ELU → Linear → GLU gating → Dropout → Add & LayerNorm

Purpose: Prevents gradient vanishing, stabilises training on noisy financial data.
The GLU gate learns to suppress irrelevant information adaptively.
"""

import torch
import torch.nn as nn


class GatedResidualBlock(nn.Module):
    """Standalone Gated Residual Block for wrapping major architecture components.
    
    Can be used to wrap:
      - Post-LSTM features
      - Post-attention features
      - Any intermediate representation
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = None,
        output_dim: int = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        hidden_dim = hidden_dim or input_dim
        output_dim = output_dim or input_dim

        # Main path
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.elu = nn.ELU()
        self.fc2 = nn.Linear(hidden_dim, output_dim * 2)  # *2 for GLU split
        self.dropout = nn.Dropout(dropout)

        # Layer norm on output
        self.layer_norm = nn.LayerNorm(output_dim)

        # Skip connection projection (if dimensions differ)
        self.skip_proj = None
        if input_dim != output_dim:
            self.skip_proj = nn.Linear(input_dim, output_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (..., input_dim)
        Returns:
            (..., output_dim)
        """
        # Skip connection
        residual = x if self.skip_proj is None else self.skip_proj(x)

        # Main path
        h = self.elu(self.fc1(x))
        gated = self.fc2(h)

        # GLU: split into value and gate, element-wise sigmoid gating
        value, gate = gated.chunk(2, dim=-1)
        h = value * torch.sigmoid(gate)

        h = self.dropout(h)

        # Residual + normalize
        return self.layer_norm(h + residual)
