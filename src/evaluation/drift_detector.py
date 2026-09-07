"""
FLUX Microstructure Feature Drift & Regime Shift Detector
File: src/evaluation/drift_detector.py

Monitors real-time feature distribution shifts using the Population Stability Index (PSI):
  - PSI < 0.10: Stable distribution (no shift)
  - 0.10 <= PSI < 0.25: Moderate shift (warning — monitor feature calibration)
  - PSI >= 0.25: Significant drift (triggers automatic retraining alert)
"""

from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd


class DriftDetector:
    """
    Population Stability Index (PSI) drift monitoring engine for microstructure features.
    """

    def __init__(
        self,
        psi_warning: float = 0.10,
        psi_critical: float = 0.25,
        default_bins: int = 10,
    ):
        self.psi_warning = psi_warning
        self.psi_critical = psi_critical
        self.default_bins = default_bins

    def calculate_psi(
        self,
        baseline: np.ndarray,
        target: np.ndarray,
        bins: int = 10,
    ) -> float:
        """
        Calculate Population Stability Index (PSI) between baseline and target distributions.
        """
        eps = 1e-10
        baseline = baseline[np.isfinite(baseline)]
        target = target[np.isfinite(target)]

        if len(baseline) == 0 or len(target) == 0:
            return 0.0

        # Create quantile-based bins from baseline
        quantiles = np.linspace(0, 100, bins + 1)
        bin_edges = np.percentile(baseline, quantiles)
        bin_edges = np.unique(bin_edges)  # Remove duplicates if identical values
        if len(bin_edges) < 2:
            return 0.0

        bin_edges[0] -= eps
        bin_edges[-1] += eps

        base_counts = np.histogram(baseline, bins=bin_edges)[0] / float(len(baseline))
        target_counts = np.histogram(target, bins=bin_edges)[0] / float(len(target))

        # Handle zero frequency bins using small epsilon
        base_counts = np.where(base_counts == 0, eps, base_counts)
        target_counts = np.where(target_counts == 0, eps, target_counts)

        # PSI formula = sum((target_pct - base_pct) * ln(target_pct / base_pct))
        psi_value = np.sum(
            (target_counts - base_counts) * np.log(target_counts / base_counts)
        )
        return float(np.maximum(psi_value, 0.0))

    def evaluate_feature_drift(
        self,
        baseline: np.ndarray,
        target: np.ndarray,
        feature_name: str = "feature"
    ) -> Dict[str, Any]:
        """
        Evaluate drift status for a single feature.
        """
        psi = self.calculate_psi(baseline, target, bins=self.default_bins)

        if psi < self.psi_warning:
            status = "STABLE"
        elif psi < self.psi_critical:
            status = "WARNING"
        else:
            status = "CRITICAL"

        return {
            "feature": feature_name,
            "psi": round(psi, 4),
            "status": status,
            "requires_retraining": bool(status == "CRITICAL"),
        }

    def batch_drift_check(
        self,
        baseline_df: pd.DataFrame,
        target_df: pd.DataFrame,
        features: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Scan a collection of microstructure features for regime drift.
        """
        cols = features or [
            c for c in baseline_df.columns
            if c in target_df.columns and c not in ("timestamp", "mid_price")
        ]

        results = []
        drift_count = 0
        warning_count = 0

        for col in cols:
            b_vals = baseline_df[col].values
            t_vals = target_df[col].values
            res = self.evaluate_feature_drift(b_vals, t_vals, feature_name=col)
            results.append(res)
            if res["status"] == "CRITICAL":
                drift_count += 1
            elif res["status"] == "WARNING":
                warning_count += 1

        overall_status = "STABLE"
        if drift_count > 0:
            overall_status = "CRITICAL"
        elif warning_count > 0:
            overall_status = "WARNING"

        return {
            "overall_status": overall_status,
            "critical_drift_features": drift_count,
            "warning_features": warning_count,
            "total_features_monitored": len(cols),
            "feature_details": results,
        }
