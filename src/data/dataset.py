"""
PyTorch Dataset for LOB Time Series
======================================
Sliding window dataset with strict temporal train/val/test splits.

For each index i:
  X = features[i : i + T]           # T timesteps of input features
  y_class = direction_label[i + T]   # Direction at prediction point
  y_return = return_label[i + T]     # Return magnitude at prediction point

CRITICAL: Never shuffle time series data. Train on past, validate on future.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

logger = logging.getLogger(__name__)


class LOBDataset(Dataset):
    """Sliding-window dataset for LOB time series.
    
    Each sample is a (features_window, direction_label, return_label) triple.
    """

    def __init__(
        self,
        features: np.ndarray,
        direction_labels: np.ndarray,
        return_labels: np.ndarray,
        valid_mask: np.ndarray,
        sequence_length: int = 100,
        start_idx: int = 0,
        end_idx: Optional[int] = None,
    ):
        """
        Args:
            features: (N, F) array of all features.
            direction_labels: (N,) int array of direction labels.
            return_labels: (N,) float array of return labels.
            valid_mask: (N,) boolean array of valid label positions.
            sequence_length: Number of timesteps per input window (T).
            start_idx: Start index for this split (inclusive).
            end_idx: End index for this split (exclusive). None = end.
        """
        self.sequence_length = sequence_length
        
        if end_idx is None:
            end_idx = len(features)

        # Restrict to the given split range
        self.features = features[start_idx:end_idx]
        self.direction_labels = direction_labels[start_idx:end_idx]
        self.return_labels = return_labels[start_idx:end_idx]
        self.valid_mask = valid_mask[start_idx:end_idx]

        # Build valid indices: any index i where:
        #   - We can form a full window [i, i+T)
        #   - The label at position i+T is valid
        self.valid_indices = []
        n = len(self.features)
        for i in range(n - sequence_length):
            target_idx = i + sequence_length
            if target_idx < n and self.valid_mask[target_idx]:
                self.valid_indices.append(i)

        self.valid_indices = np.array(self.valid_indices)
        logger.info(
            f"LOBDataset: {len(self.valid_indices)} valid samples "
            f"from range [{start_idx}, {end_idx}) "
            f"(T={sequence_length})"
        )

    def __len__(self) -> int:
        return len(self.valid_indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        i = self.valid_indices[idx]
        
        # Input window: T timesteps of features
        x = self.features[i : i + self.sequence_length]
        
        # Labels at the prediction point
        target_idx = i + self.sequence_length
        y_class = self.direction_labels[target_idx]
        y_return = self.return_labels[target_idx]

        return (
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(y_class, dtype=torch.long),
            torch.tensor(y_return, dtype=torch.float32),
        )


def create_temporal_splits(
    features: np.ndarray,
    direction_labels: np.ndarray,
    return_labels: np.ndarray,
    valid_mask: np.ndarray,
    sequence_length: int = 100,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> tuple[LOBDataset, LOBDataset, LOBDataset]:
    """Create chronological train/val/test splits.
    
    CRITICAL: Splits are strictly temporal — no shuffling.
    Train on past, validate on future, test on further future.
    
    Returns:
        (train_dataset, val_dataset, test_dataset)
    """
    n = len(features)
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "Split ratios must sum to 1.0"

    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    logger.info(
        f"Temporal split: train=[0, {train_end}), "
        f"val=[{train_end}, {val_end}), "
        f"test=[{val_end}, {n})"
    )

    train_ds = LOBDataset(
        features, direction_labels, return_labels, valid_mask,
        sequence_length=sequence_length,
        start_idx=0, end_idx=train_end,
    )
    val_ds = LOBDataset(
        features, direction_labels, return_labels, valid_mask,
        sequence_length=sequence_length,
        start_idx=train_end, end_idx=val_end,
    )
    test_ds = LOBDataset(
        features, direction_labels, return_labels, valid_mask,
        sequence_length=sequence_length,
        start_idx=val_end, end_idx=n,
    )

    return train_ds, val_ds, test_ds


def build_dataloaders(
    train_ds: LOBDataset,
    val_ds: LOBDataset,
    test_ds: LOBDataset,
    batch_size: int = 256,
    num_workers: int = 4,
    pin_memory: bool = True,
    persistent_workers: bool = False,
    prefetch_factor: int | None = 2,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create GPU-optimised DataLoaders.

    NOTE: shuffle=True ONLY for training. Val/test are NEVER shuffled.
    Shuffling the training set is safe because we've already split temporally —
    within the training split, order doesn't matter for SGD convergence.

    Args:
        persistent_workers: Keep worker processes alive between epochs to
            avoid the ~5s spawn overhead per epoch. Requires num_workers > 0.
        prefetch_factor: Number of batches pre-loaded by each worker in
            the background while the GPU is executing the current batch.
    """
    # persistent_workers and prefetch_factor only valid when num_workers > 0
    pw = persistent_workers and (num_workers > 0)
    pf = prefetch_factor if num_workers > 0 else None

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,   # Safe: within temporal split only
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=pw,
        prefetch_factor=pf,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=pw,
        prefetch_factor=pf,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=pw,
        prefetch_factor=pf,
    )

    logger.info(
        f"DataLoaders: train={len(train_loader)} batches, "
        f"val={len(val_loader)} batches, test={len(test_loader)} batches "
        f"(batch_size={batch_size})"
    )

    return train_loader, val_loader, test_loader
