"""
Feature Engineering Pipeline
==============================
Transforms raw LOB snapshots into 90+ structured features.

Feature Groups:
  1. Order Book Imbalance (OBI) at depths 1, 5, 10, 20
  2. Bid-ask spread (normalised)
  3. Volume imbalance ratio
  4. Trade flow imbalance (rolling 10s)
  5. Price pressure (volume-weighted distance from mid)
  6. Realised volatility (rolling 60s)
  7. Raw LOB matrix (80 features: 20 bid/ask prices + quantities)
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Compute all features from raw LOB, trade, and ticker data.
    
    All computations are vectorised with NumPy/Pandas for speed.
    Rolling features use only past data (no future leakage).
    """

    def __init__(
        self,
        depth_levels: int = 20,
        obi_depths: list[int] = None,
        trade_flow_window_ms: int = 10_000,
        volatility_window_ms: int = 60_000,
        snapshot_interval_ms: int = 100,
    ):
        self.depth_levels = depth_levels
        self.obi_depths = obi_depths or [1, 5, 10, 20]
        self.trade_flow_window_ms = trade_flow_window_ms
        self.volatility_window_ms = volatility_window_ms
        self.snapshot_interval_ms = snapshot_interval_ms

        # Window sizes in number of steps
        self._trade_flow_steps = trade_flow_window_ms // snapshot_interval_ms
        self._volatility_steps = volatility_window_ms // snapshot_interval_ms

    def compute_features(
        self,
        depth_df: pd.DataFrame,
        trades_df: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """Compute all features from raw data.
        
        Args:
            depth_df: Raw depth snapshots with columns:
                timestamp, bid_price_1..20, bid_qty_1..20, 
                ask_price_1..20, ask_qty_1..20
            trades_df: Raw trade data (optional, for trade flow features).
                
        Returns:
            DataFrame with all computed features, indexed by timestamp.
        """
        logger.info(f"Computing features for {len(depth_df)} snapshots")

        features = pd.DataFrame(index=depth_df.index)
        features["timestamp"] = depth_df["timestamp"].values

        # --- Mid-price ---
        best_bid = depth_df["bid_price_1"].values
        best_ask = depth_df["ask_price_1"].values
        mid_price = (best_bid + best_ask) / 2.0
        features["mid_price"] = mid_price

        # --- Order Book Imbalance at multiple depths ---
        for k in self.obi_depths:
            bid_vol = self._sum_volume(depth_df, "bid_qty", 1, k)
            ask_vol = self._sum_volume(depth_df, "ask_qty", 1, k)
            total = bid_vol + ask_vol
            obi = np.where(total > 0, (bid_vol - ask_vol) / total, 0.0)
            features[f"obi_{k}"] = obi

        # --- Bid-ask spread (normalised by mid-price) ---
        spread = (best_ask - best_bid) / mid_price
        features["spread"] = spread

        # --- Volume imbalance ratio (all levels) ---
        total_bid_vol = self._sum_volume(depth_df, "bid_qty", 1, self.depth_levels)
        total_ask_vol = self._sum_volume(depth_df, "ask_qty", 1, self.depth_levels)
        vol_ratio = np.where(
            total_ask_vol > 0,
            total_bid_vol / total_ask_vol,
            1.0,
        )
        features["volume_imbalance_ratio"] = vol_ratio

        # --- Price pressure (volume-weighted avg distance from mid) ---
        bid_pressure = self._compute_price_pressure(
            depth_df, mid_price, "bid_price", "bid_qty"
        )
        ask_pressure = self._compute_price_pressure(
            depth_df, mid_price, "ask_price", "ask_qty"
        )
        features["bid_pressure"] = bid_pressure
        features["ask_pressure"] = ask_pressure

        # --- Trade flow imbalance (if trade data available) ---
        if trades_df is not None and len(trades_df) > 0:
            trade_imbalance = self._compute_trade_flow(
                depth_df["timestamp"].values, trades_df
            )
            features["trade_flow_imbalance"] = trade_imbalance
        else:
            features["trade_flow_imbalance"] = 0.0

        # --- Realised volatility (rolling std of mid-price returns) ---
        mid_returns = np.zeros(len(mid_price))
        mid_returns[1:] = (mid_price[1:] - mid_price[:-1]) / mid_price[:-1]
        
        # Rolling std using pandas for efficiency
        returns_series = pd.Series(mid_returns)
        realised_vol = returns_series.rolling(
            window=self._volatility_steps, min_periods=1
        ).std().values
        features["realised_vol"] = realised_vol

        # --- Raw LOB features (normalised) ---
        raw_features = self._extract_raw_lob(depth_df, mid_price)
        for col_name, col_data in raw_features.items():
            features[col_name] = col_data

        # --- Depth volume profile features ---
        features["bid_vol_total"] = total_bid_vol
        features["ask_vol_total"] = total_ask_vol

        logger.info(
            f"Computed {len(features.columns) - 1} features "
            f"(excluding timestamp)"
        )
        return features

    def _sum_volume(
        self,
        df: pd.DataFrame,
        prefix: str,
        start_level: int,
        end_level: int,
    ) -> np.ndarray:
        """Sum volume across depth levels [start_level, end_level]."""
        cols = [f"{prefix}_{i}" for i in range(start_level, end_level + 1)]
        return df[cols].values.sum(axis=1)

    def _compute_price_pressure(
        self,
        df: pd.DataFrame,
        mid_price: np.ndarray,
        price_prefix: str,
        qty_prefix: str,
    ) -> np.ndarray:
        """Compute volume-weighted average distance from mid-price."""
        weighted_dist = np.zeros(len(df))
        total_qty = np.zeros(len(df))

        for i in range(1, self.depth_levels + 1):
            prices = df[f"{price_prefix}_{i}"].values
            qtys = df[f"{qty_prefix}_{i}"].values
            dist = np.abs(prices - mid_price) / mid_price
            weighted_dist += dist * qtys
            total_qty += qtys

        return np.where(total_qty > 0, weighted_dist / total_qty, 0.0)

    def _compute_trade_flow(
        self,
        snapshot_timestamps: np.ndarray,
        trades_df: pd.DataFrame,
    ) -> np.ndarray:
        """Compute rolling trade flow imbalance at each snapshot timestamp.
        
        Trade flow = (taker buy qty - taker sell qty) / total qty
        over the last trade_flow_window_ms.
        """
        trade_times = trades_df["timestamp"].values
        trade_qty = trades_df["quantity"].values
        is_buyer_maker = trades_df["is_buyer_maker"].values

        # Taker buy = not buyer maker, taker sell = buyer maker
        signed_qty = np.where(is_buyer_maker, -trade_qty, trade_qty)

        imbalance = np.zeros(len(snapshot_timestamps))

        for i, ts in enumerate(snapshot_timestamps):
            window_start = ts - self.trade_flow_window_ms
            mask = (trade_times >= window_start) & (trade_times <= ts)
            if mask.any():
                window_signed = signed_qty[mask]
                window_total = trade_qty[mask].sum()
                if window_total > 0:
                    imbalance[i] = window_signed.sum() / window_total

        return imbalance

    def _extract_raw_lob(
        self,
        df: pd.DataFrame,
        mid_price: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Extract and normalise raw LOB features (80 total).
        
        Prices: divided by mid-price (scale invariant).
        Quantities: raw values (will be z-scored in normalisation step).
        """
        features = {}

        for i in range(1, self.depth_levels + 1):
            # Normalised prices (relative to mid)
            features[f"raw_bid_price_{i}"] = (
                df[f"bid_price_{i}"].values / mid_price
            )
            features[f"raw_ask_price_{i}"] = (
                df[f"ask_price_{i}"].values / mid_price
            )
            # Raw quantities
            features[f"raw_bid_qty_{i}"] = df[f"bid_qty_{i}"].values
            features[f"raw_ask_qty_{i}"] = df[f"ask_qty_{i}"].values

        return features

    def get_feature_names(self) -> list[str]:
        """Return ordered list of all feature column names (excluding timestamp & mid_price)."""
        names = []

        # OBI features
        for k in self.obi_depths:
            names.append(f"obi_{k}")

        # Spread & volume
        names.extend([
            "spread",
            "volume_imbalance_ratio",
            "bid_pressure",
            "ask_pressure",
            "trade_flow_imbalance",
            "realised_vol",
        ])

        # Raw LOB
        for i in range(1, self.depth_levels + 1):
            names.extend([
                f"raw_bid_price_{i}",
                f"raw_ask_price_{i}",
                f"raw_bid_qty_{i}",
                f"raw_ask_qty_{i}",
            ])

        # Totals
        names.extend(["bid_vol_total", "ask_vol_total"])

        return names
