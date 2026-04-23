"""
Unit Tests — Feature Engineering
==================================
Verifies correctness of the feature engineering pipeline:
  - OBI ∈ [−1, +1]
  - Spread is always positive
  - No NaN after rolling windows
  - Feature counts match expected
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from data.synthetic import SyntheticLOBGenerator
from data.features import FeatureEngineer


@pytest.fixture
def sample_data():
    """Generate a small synthetic dataset for testing."""
    generator = SyntheticLOBGenerator(num_snapshots=1000, seed=42)
    return generator.generate()


@pytest.fixture
def feature_engineer():
    return FeatureEngineer(depth_levels=20)


class TestFeatureEngineering:
    """Test suite for the feature engineering pipeline."""

    def test_obi_bounds(self, sample_data, feature_engineer):
        """OBI must be in [−1, +1]."""
        features = feature_engineer.compute_features(sample_data["depth"])
        for k in [1, 5, 10, 20]:
            obi = features[f"obi_{k}"].values
            assert np.all(obi >= -1.0), f"OBI_{k} has values < -1"
            assert np.all(obi <= 1.0), f"OBI_{k} has values > 1"

    def test_spread_positive(self, sample_data, feature_engineer):
        """Normalised spread must be positive."""
        features = feature_engineer.compute_features(sample_data["depth"])
        spread = features["spread"].values
        assert np.all(spread >= 0), "Spread has negative values"

    def test_no_nan_features(self, sample_data, feature_engineer):
        """No NaN in computed features (after rolling windows settle)."""
        features = feature_engineer.compute_features(sample_data["depth"])
        # Skip first 100 rows (rolling windows need warmup)
        feature_names = feature_engineer.get_feature_names()
        for name in feature_names:
            if name in features.columns:
                vals = features[name].values[100:]
                nan_count = np.isnan(vals).sum()
                assert nan_count == 0, f"Feature {name} has {nan_count} NaN values"

    def test_feature_count(self, sample_data, feature_engineer):
        """Feature count matches expected."""
        features = feature_engineer.compute_features(sample_data["depth"])
        feature_names = feature_engineer.get_feature_names()
        # Should have 4 OBI + 6 engineered + 80 raw + 2 totals = 92
        assert len(feature_names) >= 90, (
            f"Expected at least 90 features, got {len(feature_names)}"
        )

    def test_volume_imbalance_positive(self, sample_data, feature_engineer):
        """Volume imbalance ratio must be positive."""
        features = feature_engineer.compute_features(sample_data["depth"])
        ratio = features["volume_imbalance_ratio"].values
        assert np.all(ratio > 0), "Volume imbalance has non-positive values"

    def test_output_shape(self, sample_data, feature_engineer):
        """Output DataFrame has same length as input."""
        features = feature_engineer.compute_features(sample_data["depth"])
        assert len(features) == len(sample_data["depth"])


class TestLabels:
    """Test suite for label construction."""

    def test_label_values(self, sample_data, feature_engineer):
        """Labels must be 0, 1, or 2."""
        from data.labels import LabelConstructor

        features = feature_engineer.compute_features(sample_data["depth"])
        label_constructor = LabelConstructor(lookahead_steps=100)
        direction, returns, valid = label_constructor.compute_labels(
            features["mid_price"].values
        )

        valid_labels = direction[valid]
        unique = np.unique(valid_labels)
        assert all(l in [0, 1, 2] for l in unique), f"Unexpected labels: {unique}"

    def test_valid_mask(self, sample_data, feature_engineer):
        """Last k samples must be invalid."""
        from data.labels import LabelConstructor

        features = feature_engineer.compute_features(sample_data["depth"])
        k = 100
        label_constructor = LabelConstructor(lookahead_steps=k)
        _, _, valid = label_constructor.compute_labels(
            features["mid_price"].values
        )

        # Last k should be False
        assert not any(valid[-k:]), "Last k samples should be invalid"
        # Most of the rest should be True
        assert valid[:-k].sum() > 0, "No valid samples found"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
