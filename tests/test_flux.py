"""
Unit & Integration Tests — FLUX Quantitative Intelligence Platform
File: tests/test_flux.py

Tests:
  1. ExpandedFeatureFoundry (128 features, OBI bounds, OFI, no NaNs)
  2. FluxTFT Neural Network (MultiScaleTemporalConv, shapes, gradients, explainability)
  3. FluxMultiTaskLoss (Focal, Huber, Pinball quantile loss)
  4. SelectiveClassifier (Confidence gating, Risk-Coverage Pareto curve)
  5. FluxBacktester (P&L simulation, fee & slippage modeling, Sharpe ratio)
  6. DriftDetector (PSI on identical vs shifted feature distributions)
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from data.features_foundry import ExpandedFeatureFoundry
from models.flux_tft import FluxTFT, MultiScaleTemporalConv
from models.flux_losses import FluxMultiTaskLoss, PinballLoss
from evaluation.selective_classifier import SelectiveClassifier
from evaluation.backtester import FluxBacktester
from evaluation.drift_detector import DriftDetector


@pytest.fixture
def mock_lob_data():
    """Generate 200 synthetic LOB snapshots with 20 levels."""
    n = 200
    timestamps = np.arange(1000, 1000 + n * 100, 100)
    data = {"timestamp": timestamps}

    mid = 65000.0 + np.cumsum(np.random.randn(n) * 2.0)
    for i in range(1, 21):
        data[f"bid_price_{i}"] = mid - (i * 0.5)
        data[f"ask_price_{i}"] = mid + (i * 0.5)
        data[f"bid_qty_{i}"] = np.random.uniform(0.5, 5.0, size=n)
        data[f"ask_qty_{i}"] = np.random.uniform(0.5, 5.0, size=n)

    depth_df = pd.DataFrame(data)

    trades_data = {
        "timestamp": np.linspace(1000, 1000 + n * 100, 500),
        "quantity": np.random.uniform(0.1, 2.0, size=500),
        "is_buyer_maker": np.random.choice([True, False], size=500),
    }
    trades_df = pd.DataFrame(trades_data)

    return depth_df, trades_df


class TestExpandedFeatureFoundry:
    """Test the 128-feature microstructure engine."""

    def test_feature_count_and_names(self, mock_lob_data):
        depth_df, trades_df = mock_lob_data
        foundry = ExpandedFeatureFoundry(depth_levels=20)
        features_df = foundry.compute_all_features(depth_df, trades_df)

        feature_cols = [c for c in features_df.columns if c not in ("timestamp", "mid_price")]
        assert len(feature_cols) == 128, f"Expected 128 features, got {len(feature_cols)}"

        names = foundry.get_feature_names()
        assert len(names) == 128
        assert set(names) == set(feature_cols)

    def test_obi_bounds(self, mock_lob_data):
        depth_df, trades_df = mock_lob_data
        foundry = ExpandedFeatureFoundry(depth_levels=20)
        df = foundry.compute_all_features(depth_df, trades_df)

        for k in [1, 2, 5, 10, 20]:
            obi_col = f"obi_{k}"
            assert (df[obi_col] >= -1.0 - 1e-6).all(), f"{obi_col} < -1.0"
            assert (df[obi_col] <= 1.0 + 1e-6).all(), f"{obi_col} > 1.0"

    def test_spread_positive(self, mock_lob_data):
        depth_df, trades_df = mock_lob_data
        foundry = ExpandedFeatureFoundry(depth_levels=20)
        df = foundry.compute_all_features(depth_df, trades_df)

        for i in range(1, 21):
            assert (df[f"spread_l{i}"] >= 0.0).all()

    def test_no_nan_features(self, mock_lob_data):
        depth_df, trades_df = mock_lob_data
        foundry = ExpandedFeatureFoundry(depth_levels=20)
        df = foundry.compute_all_features(depth_df, trades_df)

        assert not df.isna().any().any(), "Found NaN in computed features"
        assert not np.isinf(df.values).any(), "Found Inf in computed features"


class TestFluxTFT:
    """Test the enhanced FLUX-TFT neural model."""

    def test_forward_shapes(self):
        batch, seq, feat_dim = 4, 100, 128
        model = FluxTFT(input_dim=feat_dim, d_model=64, n_heads=4)
        x = torch.randn(batch, seq, feat_dim)

        out = model(x, return_attention=True, return_gate_weights=True)

        assert out["class_logits"].shape == (batch, 3)
        assert out["return_pred"].shape == (batch, 1)
        assert out["quantiles"].shape == (batch, 3)
        assert out["attention_weights"].shape == (batch, 4, seq, seq)
        assert out["gate_weights"].shape == (batch, seq, feat_dim)

    def test_gradient_flow(self):
        batch, seq, feat_dim = 2, 50, 128
        model = FluxTFT(input_dim=feat_dim, d_model=32, n_heads=2)
        x = torch.randn(batch, seq, feat_dim)

        out = model(x)
        loss = out["class_logits"].sum() + out["return_pred"].sum() + out["quantiles"].sum()
        loss.backward()

        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No grad for {name}"
                assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"

    def test_multiscale_conv(self):
        conv = MultiScaleTemporalConv(d_model=64)
        x = torch.randn(4, 100, 64)
        out = conv(x)
        assert out.shape == (4, 100, 64)


class TestFluxLosses:
    """Test composite multi-task loss with quantiles."""

    def test_loss_computation(self):
        loss_fn = FluxMultiTaskLoss(alpha=0.5, beta=0.3, gamma=0.2)
        batch = 8
        logits = torch.randn(batch, 3, requires_grad=True)
        class_targets = torch.tensor([0, 1, 2, 0, 1, 2, 1, 0])
        return_preds = torch.randn(batch, 1, requires_grad=True)
        return_targets = torch.randn(batch, 1)
        quantiles = torch.randn(batch, 3, requires_grad=True)

        total_loss, metrics = loss_fn(logits, class_targets, return_preds, return_targets, quantiles)

        assert total_loss.item() > 0.0
        assert "focal_loss" in metrics
        assert "huber_loss" in metrics
        assert "pinball_loss" in metrics

        total_loss.backward()
        assert logits.grad is not None
        assert return_preds.grad is not None
        assert quantiles.grad is not None


class TestSelectiveClassifier:
    """Test selective gating and Pareto curve generation."""

    def test_selective_gating(self):
        np.random.seed(42)
        n = 1000
        # High confidence for class 2 (UP)
        probs = np.random.dirichlet([1, 1, 5], size=n)
        quantiles = np.zeros((n, 3))
        quantiles[:, 0] = -0.001
        quantiles[:, 1] = 0.001
        quantiles[:, 2] = 0.002
        y_true = np.random.choice([0, 1, 2], size=n, p=[0.2, 0.2, 0.6])

        clf = SelectiveClassifier(confidence_threshold=0.60)
        res = clf.evaluate_gated_predictions(probs, quantiles, y_true)

        assert 0.0 < res["coverage_pct"] <= 100.0
        assert res["directional_accuracy"] >= 0.0
        assert res["actionable_trades"] > 0

    def test_threshold_frontier_scan(self):
        n = 500
        probs = np.random.dirichlet([2, 1, 3], size=n)
        quantiles = np.random.uniform(-0.001, 0.001, size=(n, 3))
        y_true = np.random.choice([0, 1, 2], size=n)

        frontier = SelectiveClassifier.scan_threshold_frontier(probs, quantiles, y_true, thresholds=[0.5, 0.6, 0.7])
        assert len(frontier) == 3
        # Coverage should decrease as threshold increases
        assert frontier[0]["coverage_pct"] >= frontier[1]["coverage_pct"] >= frontier[2]["coverage_pct"]


class TestFluxBacktester:
    """Test quantitative execution simulation with fees."""

    def test_backtest_execution(self):
        n = 1000
        mid_prices = 65000.0 + np.cumsum(np.random.randn(n) * 5.0)
        spreads = np.full(n, 0.0002)  # 2 bps spread
        actions = np.zeros(n)
        # Alternate buy and sell actions
        actions[::150] = 1
        actions[75::150] = -1

        backtester = FluxBacktester(taker_fee_bps=2.0, slippage_spread_mult=0.5, initial_capital=50_000.0)
        metrics = backtester.run_backtest(mid_prices, spreads, actions, horizon_steps=50)

        assert "total_pnl_pct" in metrics
        assert "sharpe_ratio" in metrics
        assert "win_rate_pct" in metrics
        assert "max_drawdown_pct" in metrics
        assert "profit_factor" in metrics
        assert metrics["num_trades"] > 0
        assert len(metrics["equity_curve"]) > 1


class TestDriftDetector:
    """Test PSI drift detector."""

    def test_psi_identical(self):
        detector = DriftDetector()
        data = np.random.randn(1000)
        psi = detector.calculate_psi(data, data)
        assert psi < 0.05

    def test_psi_shifted(self):
        detector = DriftDetector()
        base = np.random.normal(0, 1, size=2000)
        shifted = np.random.normal(3, 1, size=2000)
        psi = detector.calculate_psi(base, shifted)
        assert psi > 0.25
        res = detector.evaluate_feature_drift(base, shifted, "obi_1")
        assert res["status"] == "CRITICAL"
        assert res["requires_retraining"] is True
