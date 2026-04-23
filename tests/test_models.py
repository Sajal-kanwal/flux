"""
Unit Tests — Model Architectures
====================================
Smoke tests for model forward passes:
  - Correct output shapes
  - Gradient flow (no vanishing/exploding)
  - Attention weight shapes
  - Parameter counts
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from models.deeplob import DeepLOB
from models.deeplob_mt import DeepLOBMultiTask
from models.lob_transformer import LOBTransformer


BATCH = 4
SEQ_LEN = 100
RAW_FEATURES = 40
ALL_FEATURES = 90


class TestDeepLOB:
    """Test the base DeepLOB model."""

    def test_forward_shape(self):
        model = DeepLOB(input_features=RAW_FEATURES, sequence_length=SEQ_LEN)
        x = torch.randn(BATCH, SEQ_LEN, RAW_FEATURES)
        logits, hidden = model(x)
        assert logits.shape == (BATCH, 3), f"Expected (4, 3), got {logits.shape}"
        assert hidden.shape == (BATCH, 64), f"Expected (4, 64), got {hidden.shape}"

    def test_gradient_flow(self):
        model = DeepLOB(input_features=RAW_FEATURES, sequence_length=SEQ_LEN)
        x = torch.randn(BATCH, SEQ_LEN, RAW_FEATURES)
        logits, _ = model(x)
        loss = logits.sum()
        loss.backward()
        
        # Check gradients exist and are finite
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"
                assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"

    def test_parameter_count(self):
        model = DeepLOB(input_features=RAW_FEATURES, sequence_length=SEQ_LEN)
        params = model.count_parameters()
        assert params > 0
        assert params < 1_000_000  # Should be well under 1M params


class TestDeepLOBMT:
    """Test the multi-task DeepLOB."""

    def test_forward_shape(self):
        model = DeepLOBMultiTask(input_features=RAW_FEATURES, sequence_length=SEQ_LEN)
        x = torch.randn(BATCH, SEQ_LEN, RAW_FEATURES)
        logits, returns = model(x)
        assert logits.shape == (BATCH, 3)
        assert returns.shape == (BATCH, 1)

    def test_dual_head_gradients(self):
        model = DeepLOBMultiTask(input_features=RAW_FEATURES, sequence_length=SEQ_LEN)
        x = torch.randn(BATCH, SEQ_LEN, RAW_FEATURES)
        logits, returns = model(x)
        loss = logits.sum() + returns.sum()
        loss.backward()

        # Both heads should receive gradients
        assert model.base.fc.weight.grad is not None
        assert model.regression_head[1].weight.grad is not None


class TestLOBTransformer:
    """Test the LOB-Transformer model."""

    def test_forward_shape(self):
        model = LOBTransformer(input_dim=ALL_FEATURES, use_vsn=False)
        x = torch.randn(BATCH, SEQ_LEN, ALL_FEATURES)
        output = model(x)
        assert output["class_logits"].shape == (BATCH, 3)
        assert output["return_pred"].shape == (BATCH, 1)

    def test_forward_with_vsn(self):
        model = LOBTransformer(input_dim=ALL_FEATURES, use_vsn=True)
        x = torch.randn(BATCH, SEQ_LEN, ALL_FEATURES)
        output = model(x, return_gate_weights=True)
        assert output["class_logits"].shape == (BATCH, 3)
        if "gate_weights" in output:
            assert output["gate_weights"].shape == (BATCH, SEQ_LEN, ALL_FEATURES)

    def test_attention_weights_shape(self):
        model = LOBTransformer(input_dim=ALL_FEATURES, n_heads=4, use_vsn=False)
        x = torch.randn(BATCH, SEQ_LEN, ALL_FEATURES)
        output = model(x, return_attention=True)
        attn = output["attention_weights"]
        assert attn.shape == (BATCH, 4, SEQ_LEN, SEQ_LEN)

    def test_gradient_flow(self):
        model = LOBTransformer(input_dim=ALL_FEATURES, use_vsn=False)
        x = torch.randn(BATCH, SEQ_LEN, ALL_FEATURES)
        output = model(x)
        loss = output["class_logits"].sum() + output["return_pred"].sum()
        loss.backward()

        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"
                assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"

    def test_overfit_single_batch(self):
        """Model should be able to overfit a single batch (sanity check)."""
        model = LOBTransformer(input_dim=10, d_model=16, n_heads=2, use_vsn=False)
        x = torch.randn(8, 50, 10)
        y = torch.randint(0, 3, (8,))

        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        criterion = torch.nn.CrossEntropyLoss()

        initial_loss = None
        for step in range(50):
            optimizer.zero_grad()
            output = model(x)
            loss = criterion(output["class_logits"], y)
            if initial_loss is None:
                initial_loss = loss.item()
            loss.backward()
            optimizer.step()

        final_loss = loss.item()
        assert final_loss < initial_loss, (
            f"Model failed to overfit: initial={initial_loss:.4f}, final={final_loss:.4f}"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
