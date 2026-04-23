"""
Evaluation Metrics
====================
Computes all metrics specified in the PRD:

Primary:
  - F1 macro (lead metric — handles class imbalance)
  - Matthews Correlation Coefficient (MCC — robust 3-class metric)
  - Directional accuracy (quality of actionable signals only)

Regression:
  - MAE (magnitude accuracy)
  - Spearman ρ (directional consistency of regression head)

Reporting:
  - Per-class precision, recall, F1
  - Confusion matrix
"""

import logging
from typing import Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    mean_absolute_error,
    precision_recall_fscore_support,
)
from scipy.stats import spearmanr

logger = logging.getLogger(__name__)


class Evaluator:
    """Compute all evaluation metrics for LOB prediction."""

    LABEL_NAMES = ["down", "flat", "up"]

    def __init__(self, num_classes: int = 3):
        self.num_classes = num_classes

    def compute(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_return_true: Optional[np.ndarray] = None,
        y_return_pred: Optional[np.ndarray] = None,
    ) -> dict:
        """Compute all metrics.
        
        Args:
            y_true: True direction labels (int array).
            y_pred: Predicted direction labels (int array).
            y_return_true: True returns (optional, for regression metrics).
            y_return_pred: Predicted returns (optional, for regression metrics).
            
        Returns:
            Dictionary of all computed metrics.
        """
        metrics = {}

        # === Classification Metrics ===
        # Accuracy
        metrics["accuracy"] = accuracy_score(y_true, y_pred)

        # F1 scores
        metrics["f1_macro"] = f1_score(
            y_true, y_pred, average="macro", zero_division=0
        )
        metrics["f1_weighted"] = f1_score(
            y_true, y_pred, average="weighted", zero_division=0
        )

        # Per-class metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, average=None, zero_division=0
        )
        for i, name in enumerate(self.LABEL_NAMES[: self.num_classes]):
            metrics[f"precision_{name}"] = precision[i] if i < len(precision) else 0
            metrics[f"recall_{name}"] = recall[i] if i < len(recall) else 0
            metrics[f"f1_{name}"] = f1[i] if i < len(f1) else 0

        # MCC — more robust than F1 for imbalanced problems
        metrics["mcc"] = matthews_corrcoef(y_true, y_pred)

        # Directional accuracy — exclude flat predictions
        metrics["directional_accuracy"] = self._directional_accuracy(
            y_true, y_pred
        )

        # Confusion matrix (stored as flat list for logging)
        cm = confusion_matrix(
            y_true, y_pred, labels=list(range(self.num_classes))
        )
        metrics["confusion_matrix"] = cm.tolist()

        # === Regression Metrics (if available) ===
        if y_return_true is not None and y_return_pred is not None:
            metrics["mae"] = mean_absolute_error(y_return_true, y_return_pred)
            rho, p_value = spearmanr(y_return_true, y_return_pred)
            metrics["spearman_rho"] = rho if not np.isnan(rho) else 0.0
            metrics["spearman_pvalue"] = p_value if not np.isnan(p_value) else 1.0

        return metrics

    def _directional_accuracy(
        self, y_true: np.ndarray, y_pred: np.ndarray
    ) -> float:
        """Accuracy on non-flat predictions only.
        
        Measures quality of actionable signals — excludes the
        majority 'flat' class from the accuracy calculation.
        """
        # Only consider samples where the model predicted non-flat
        non_flat_mask = y_pred != 1  # 1 = flat
        if non_flat_mask.sum() == 0:
            return 0.0

        return accuracy_score(y_true[non_flat_mask], y_pred[non_flat_mask])

    def print_report(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        title: str = "Evaluation Report",
    ):
        """Print a formatted classification report."""
        print(f"\n{'=' * 60}")
        print(f"  {title}")
        print(f"{'=' * 60}")
        print(
            classification_report(
                y_true,
                y_pred,
                target_names=self.LABEL_NAMES[: self.num_classes],
                zero_division=0,
            )
        )
        print(f"MCC: {matthews_corrcoef(y_true, y_pred):.4f}")
        print(
            f"Directional Accuracy: "
            f"{self._directional_accuracy(y_true, y_pred):.4f}"
        )
        print(f"{'=' * 60}\n")
