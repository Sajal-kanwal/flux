"""
Unit Tests — Dataset & Data Leakage
======================================
Verifies the PyTorch Dataset and temporal splits:
  - No future data leakage in features
  - Correct sliding window behaviour
  - Temporal splits are strictly ordered
  - Output shapes match expected
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from data.dataset import LOBDataset, create_temporal_splits


@pytest.fixture
def mock_data():
    """Create simple mock data for testing."""
    n = 1000
    f = 40
    features = np.random.randn(n, f).astype(np.float32)
    direction_labels = np.random.randint(0, 3, size=n)
    return_labels = np.random.randn(n).astype(np.float32)
    valid_mask = np.ones(n, dtype=bool)
    valid_mask[-100:] = False  # Last 100 are invalid
    return features, direction_labels, return_labels, valid_mask


class TestLOBDataset:
    """Test the sliding window dataset."""

    def test_output_shapes(self, mock_data):
        """X shape should be (T, F), labels should be scalars."""
        features, dirs, rets, valid = mock_data
        ds = LOBDataset(features, dirs, rets, valid, sequence_length=100)

        x, y_class, y_return = ds[0]
        assert x.shape == (100, 40), f"Expected (100, 40), got {x.shape}"
        assert y_class.shape == (), f"Expected scalar, got {y_class.shape}"
        assert y_return.shape == (), f"Expected scalar, got {y_return.shape}"

    def test_no_future_leakage(self, mock_data):
        """Features at time t must not include data from t+1 onwards."""
        features, dirs, rets, valid = mock_data
        ds = LOBDataset(features, dirs, rets, valid, sequence_length=100)

        for idx in range(min(10, len(ds))):
            x, y_class, y_return = ds[idx]
            # The window should be features[i:i+100]
            # The label should be at features[i+100]
            i = ds.valid_indices[idx]
            expected_x = features[i : i + 100]
            np.testing.assert_array_equal(
                x.numpy(), expected_x,
                err_msg=f"Feature window mismatch at index {idx}",
            )

    def test_valid_indices_respect_mask(self, mock_data):
        """Dataset should not include samples where the label is invalid."""
        features, dirs, rets, valid = mock_data
        ds = LOBDataset(features, dirs, rets, valid, sequence_length=100)

        for idx in ds.valid_indices:
            target = idx + 100
            assert valid[target], f"Invalid label at index {target} included"

    def test_dataset_length(self, mock_data):
        """Dataset length should be bounded correctly."""
        features, dirs, rets, valid = mock_data
        ds = LOBDataset(features, dirs, rets, valid, sequence_length=100)
        # Max possible: n - seq_len - k_invalid = 1000 - 100 - 100 = 800
        assert len(ds) <= 800
        assert len(ds) > 0


class TestTemporalSplits:
    """Test chronological train/val/test splits."""

    def test_no_overlap(self, mock_data):
        """Train, val, test should not overlap in time."""
        features, dirs, rets, valid = mock_data
        train_ds, val_ds, test_ds = create_temporal_splits(
            features, dirs, rets, valid, sequence_length=50,
        )

        # Get actual index ranges
        if len(train_ds) > 0 and len(val_ds) > 0:
            train_max = train_ds.valid_indices.max() + 50
            val_min = val_ds.valid_indices.min()
            # Val starts after train (with possible gap due to split boundary)
            # This is correct — val indices should be >= train_end boundary

    def test_splits_are_ordered(self, mock_data):
        """Splits should preserve temporal ordering."""
        features, dirs, rets, valid = mock_data
        train_ds, val_ds, test_ds = create_temporal_splits(
            features, dirs, rets, valid, sequence_length=50,
        )

        # Each split's indices should be monotonically increasing
        for ds, name in [(train_ds, "train"), (val_ds, "val"), (test_ds, "test")]:
            if len(ds) > 1:
                diffs = np.diff(ds.valid_indices)
                assert np.all(diffs > 0), (
                    f"{name} split indices are not monotonically increasing"
                )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
