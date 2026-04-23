"""
Label Construction
===================
Computes prediction targets for mid-price movement:

1. Direction label (3-class): up (+1), flat (0), down (-1)
   Based on thresholded mid-price change k steps ahead.

2. Return label (continuous): (future_mid - current_mid) / current_mid
   Raw return magnitude for the regression head.
"""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class LabelConstructor:
    """Construct prediction labels from mid-price data.
    
    CRITICAL: Labels look k steps into the future. The label for timestep t
    uses data from timestep t+k. Features at time t must NEVER include
    data from t+1 onward.
    """

    # Label mapping
    LABEL_DOWN = 0
    LABEL_FLAT = 1
    LABEL_UP = 2

    def __init__(
        self,
        lookahead_steps: int = 100,
        direction_threshold: float = 0.0001,
    ):
        """
        Args:
            lookahead_steps: Number of steps to look ahead (k).
                             At 100ms intervals, k=100 → 10 seconds.
            direction_threshold: Threshold for direction classification.
                                 0.0001 = 0.01% of mid-price.
        """
        self.lookahead_steps = lookahead_steps
        self.direction_threshold = direction_threshold

    def compute_labels(
        self,
        mid_prices: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute both direction and return labels.
        
        Args:
            mid_prices: Array of mid-prices at each timestep.
            
        Returns:
            Tuple of (direction_labels, return_labels, valid_mask):
              - direction_labels: int array, 0=down, 1=flat, 2=up
              - return_labels: float array, (future - current) / current
              - valid_mask: boolean array, True where labels are computable
                           (last k steps are invalid — no future data)
        """
        n = len(mid_prices)
        k = self.lookahead_steps

        # Future mid-prices (shifted by k)
        future_prices = np.zeros(n)
        future_prices[:n - k] = mid_prices[k:]
        future_prices[n - k:] = np.nan

        # Return: (future - current) / current
        returns = (future_prices - mid_prices) / mid_prices

        # Direction: threshold-based 3-class
        direction = np.full(n, self.LABEL_FLAT, dtype=np.int64)
        direction[returns > self.direction_threshold] = self.LABEL_UP
        direction[returns < -self.direction_threshold] = self.LABEL_DOWN

        # Valid mask: last k samples have no future data
        valid = np.ones(n, dtype=bool)
        valid[n - k:] = False

        # Log class balance
        valid_dirs = direction[valid]
        n_valid = valid.sum()
        counts = {
            "down": (valid_dirs == self.LABEL_DOWN).sum(),
            "flat": (valid_dirs == self.LABEL_FLAT).sum(),
            "up": (valid_dirs == self.LABEL_UP).sum(),
        }
        logger.info(
            f"Label distribution (k={k}, threshold={self.direction_threshold}):"
        )
        for cls, count in counts.items():
            pct = count / n_valid * 100 if n_valid > 0 else 0
            logger.info(f"  {cls}: {count} ({pct:.1f}%)")

        return direction, returns, valid

    def compute_class_weights(
        self, direction_labels: np.ndarray, valid_mask: np.ndarray
    ) -> np.ndarray:
        """Compute inverse-frequency class weights for balanced training.
        
        Returns:
            Array of shape (num_classes,) with weights inversely proportional
            to class frequency. Used in weighted CrossEntropy loss.
        """
        valid_labels = direction_labels[valid_mask]
        n = len(valid_labels)
        num_classes = 3

        weights = np.zeros(num_classes)
        for c in range(num_classes):
            count = (valid_labels == c).sum()
            if count > 0:
                weights[c] = n / (num_classes * count)
            else:
                weights[c] = 1.0

        logger.info(f"Class weights: {weights}")
        return weights
