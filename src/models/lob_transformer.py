"""
LOB-Transformer — TFT-Inspired Multi-Task Model
==================================================
The core model of this project. Designed to beat DeepLOB on LOB prediction.

Architecture pipeline:
  1. Input projection: Linear(F, d_model) per timestep
  2. Learnable positional encoding (not sinusoidal — no natural periodicity)
  3. Variable Selection Network (learns which features matter per timestep)
  4. 2-layer LSTM encoder (local temporal patterns)
  5. Multi-head self-attention (4 heads — long-range dependencies)
  6. Gated residual connections (stabilise training on noisy data)
  7. Classification head: Linear(d_model, 3) → softmax
  8. Regression head: Linear(d_model, 1) → Huber loss

Key advantages over DeepLOB:
  - Attention learns non-local dependencies (vs LSTM bottleneck)
  - VSN provides built-in interpretability (vs black-box CNN)
  - Multi-task heads share information (vs single-task only)
"""

import torch
import torch.nn as nn

from models.components.variable_selection import VariableSelectionNetwork
from models.components.gated_residual import GatedResidualBlock
from models.components.attention import MultiHeadSelfAttention
from models.components.positional import LearnablePositionalEncoding


class LOBTransformer(nn.Module):
    """LOB-Transformer: Variable-Selection Attention for LOB Prediction.
    
    Combines the best of TFT (interpretable feature selection) with
    a hybrid LSTM+Attention architecture for high-frequency LOB data.
    """

    def __init__(
        self,
        input_dim: int = 90,
        d_model: int = 64,
        n_heads: int = 4,
        lstm_hidden: int = 64,
        lstm_layers: int = 2,
        num_classes: int = 3,
        dropout: float = 0.1,
        max_seq_len: int = 500,
        use_vsn: bool = True,
    ):
        """
        Args:
            input_dim: Number of input features per timestep.
            d_model: Model dimension throughout the network.
            n_heads: Number of attention heads.
            lstm_hidden: LSTM hidden dimension.
            lstm_layers: Number of LSTM layers.
            num_classes: Number of direction classes (3: up/flat/down).
            dropout: Dropout rate.
            max_seq_len: Maximum supported sequence length.
            use_vsn: Whether to use Variable Selection Network.
        """
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        self.use_vsn = use_vsn

        # ===== 1. Input Projection =====
        self.input_projection = nn.Linear(input_dim, d_model)

        # ===== 2. Positional Encoding =====
        self.positional_encoding = LearnablePositionalEncoding(
            d_model=d_model, max_len=max_seq_len, dropout=dropout
        )

        # ===== 3. Variable Selection Network (optional) =====
        self.vsn = None
        if use_vsn:
            self.vsn = VariableSelectionNetwork(
                input_dim=input_dim,
                num_features=input_dim,
                hidden_dim=d_model,
                dropout=dropout,
            )
            # When using VSN, we need a projection from VSN output to d_model
            self.vsn_projection = nn.Linear(d_model, d_model)

        # ===== 4. LSTM Encoder =====
        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0,
            bidirectional=False,  # Causal: only look at past
        )

        # ===== 5. Post-LSTM GRN =====
        self.post_lstm_grn = GatedResidualBlock(
            input_dim=lstm_hidden,
            hidden_dim=d_model,
            output_dim=d_model,
            dropout=dropout,
        )

        # ===== 6. Multi-Head Self-Attention =====
        self.attention = MultiHeadSelfAttention(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
        )

        # ===== 7. Post-Attention GRN =====
        self.post_attention_grn = GatedResidualBlock(
            input_dim=d_model,
            hidden_dim=d_model,
            output_dim=d_model,
            dropout=dropout,
        )

        # ===== 8. Output Heads =====
        # Classification head: direction prediction
        self.classification_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, num_classes),
        )

        # Regression head: return magnitude prediction
        self.regression_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
        return_gate_weights: bool = False,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            x: (batch, seq_len, input_dim) — raw feature input
            return_attention: If True, include attention weights in output.
            return_gate_weights: If True, include VSN gate weights in output.

        Returns:
            Dictionary with keys:
                'class_logits': (batch, num_classes)
                'return_pred': (batch, 1)
                'attention_weights': (batch, n_heads, seq, seq) — optional
                'gate_weights': (batch, seq, num_features) — optional
        """
        output = {}

        # ===== Variable Selection =====
        gate_weights = None
        if self.use_vsn and self.vsn is not None:
            vsn_out, gate_weights = self.vsn(x)  # (batch, seq, d_model)
            h = self.vsn_projection(vsn_out)
        else:
            h = self.input_projection(x)  # (batch, seq, d_model)

        # ===== Positional Encoding =====
        h = self.positional_encoding(h)

        # ===== LSTM Encoder =====
        lstm_out, _ = self.lstm(h)  # (batch, seq, lstm_hidden)

        # ===== Post-LSTM GRN =====
        h = self.post_lstm_grn(lstm_out)  # (batch, seq, d_model)

        # ===== Multi-Head Self-Attention =====
        attn_out, attention_weights = self.attention(
            h, return_attention=return_attention or True
        )

        # ===== Post-Attention GRN (residual from LSTM) =====
        h = self.post_attention_grn(attn_out + h)  # (batch, seq, d_model)

        # ===== Take final timestep representation =====
        final_hidden = h[:, -1, :]  # (batch, d_model)

        # ===== Dual Prediction Heads =====
        class_logits = self.classification_head(final_hidden)  # (batch, num_classes)
        return_pred = self.regression_head(final_hidden)  # (batch, 1)

        output["class_logits"] = class_logits
        output["return_pred"] = return_pred

        if return_attention and attention_weights is not None:
            output["attention_weights"] = attention_weights

        if return_gate_weights and gate_weights is not None:
            output["gate_weights"] = gate_weights

        return output

    def count_parameters(self) -> int:
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_attention_weights(self, x: torch.Tensor) -> torch.Tensor:
        """Extract attention weights for a batch (for visualisation).
        
        Args:
            x: (batch, seq_len, input_dim)
        Returns:
            (batch, n_heads, seq_len, seq_len)
        """
        with torch.no_grad():
            output = self.forward(x, return_attention=True)
        return output.get("attention_weights")

    def get_gate_weights(self, x: torch.Tensor) -> torch.Tensor:
        """Extract VSN gate weights for a batch (for feature importance).
        
        Args:
            x: (batch, seq_len, input_dim)
        Returns:
            (batch, seq_len, num_features) or None if VSN disabled
        """
        if not self.use_vsn:
            return None
        with torch.no_grad():
            output = self.forward(x, return_gate_weights=True)
        return output.get("gate_weights")
