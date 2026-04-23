"""
Variable Selection Network (VSN)
==================================
From the Temporal Fusion Transformer (Lim et al., 2020).

Learns per-timestep feature importance via softmax gating.
This is the interpretability component: the gate weights tell you
which features the model considers most predictive at each moment.

Example insight: "At 14:32:05, OBI at depth 5 was the most predictive feature."
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedResidualNetwork(nn.Module):
    """Gated Residual Network — building block for VSN.
    
    Architecture: Linear → ELU → Linear → GLU gating → Dropout → Add&LayerNorm
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int = None,
        dropout: float = 0.1,
        context_dim: int = None,
    ):
        super().__init__()
        output_dim = output_dim or input_dim

        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.elu = nn.ELU()
        self.fc2 = nn.Linear(hidden_dim, output_dim * 2)  # *2 for GLU
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(output_dim)

        # Optional context input
        self.context_fc = None
        if context_dim is not None:
            self.context_fc = nn.Linear(context_dim, hidden_dim, bias=False)

        # Projection if input_dim != output_dim
        self.projection = None
        if input_dim != output_dim:
            self.projection = nn.Linear(input_dim, output_dim)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Args:
            x: (batch, ..., input_dim)
            context: optional (batch, ..., context_dim)
        Returns:
            (batch, ..., output_dim)
        """
        residual = x if self.projection is None else self.projection(x)

        hidden = self.fc1(x)
        if self.context_fc is not None and context is not None:
            hidden = hidden + self.context_fc(context)
        hidden = self.elu(hidden)

        gated = self.fc2(hidden)
        # GLU: split in half, sigmoid-gate one half with the other
        value, gate = gated.chunk(2, dim=-1)
        gated_out = value * torch.sigmoid(gate)

        gated_out = self.dropout(gated_out)
        return self.layer_norm(gated_out + residual)


class VariableSelectionNetwork(nn.Module):
    """Variable Selection Network — learns which features matter at each timestep.
    
    For each timestep, computes softmax weights over input features (or groups
    of features), then outputs the weighted combination.
    
    The gate weights are extracted for interpretability analysis.
    """

    def __init__(
        self,
        input_dim: int,
        num_features: int,
        hidden_dim: int = 64,
        dropout: float = 0.1,
    ):
        """
        Args:
            input_dim: Dimension of the full input vector per timestep.
            num_features: Number of individual features (for gating).
            hidden_dim: Hidden dimension for GRN processing.
            dropout: Dropout rate.
        """
        super().__init__()
        self.num_features = num_features
        self.input_dim = input_dim

        # Feature-level GRN: process each feature independently
        # We assume input_dim == num_features for simplicity
        # Each feature gets its own GRN
        self.feature_grns = nn.ModuleList([
            GatedResidualNetwork(1, hidden_dim, hidden_dim, dropout)
            for _ in range(num_features)
        ])

        # Flattened GRN for computing gate weights
        self.gate_grn = GatedResidualNetwork(
            input_dim, hidden_dim, num_features, dropout
        )

        # Output projection
        self.output_projection = nn.Linear(hidden_dim, hidden_dim)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, seq_len, input_dim)
            
        Returns:
            selected: (batch, seq_len, hidden_dim) — weighted feature combination
            gate_weights: (batch, seq_len, num_features) — softmax attention over features
        """
        batch, seq_len, _ = x.shape

        # Compute gate weights: softmax over features
        gate_weights = F.softmax(self.gate_grn(x), dim=-1)  # (batch, seq, num_features)

        # Process each feature through its GRN
        # x[:, :, i] → (batch, seq, 1) → GRN → (batch, seq, hidden_dim)
        feature_outputs = []
        for i, grn in enumerate(self.feature_grns):
            feat = x[:, :, i : i + 1]  # (batch, seq, 1)
            processed = grn(feat)  # (batch, seq, hidden_dim)
            feature_outputs.append(processed)

        # Stack: (batch, seq, num_features, hidden_dim)
        stacked = torch.stack(feature_outputs, dim=2)

        # Weight by gate: (batch, seq, num_features, 1) * (batch, seq, num_features, hidden_dim)
        gate_expanded = gate_weights.unsqueeze(-1)  # (batch, seq, num_features, 1)
        weighted = (gate_expanded * stacked).sum(dim=2)  # (batch, seq, hidden_dim)

        # Project output
        selected = self.output_projection(weighted)

        return selected, gate_weights
