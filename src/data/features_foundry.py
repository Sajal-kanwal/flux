"""
FLUX Feature Foundry — 128 Microstructure Feature Engine
File: src/data/features_foundry.py

Transforms raw LOB snapshots into 128 continuous, scale-invariant microstructure signals:
  1. Micro-Prices & deviations from mid (L1 and L5 volume-weighted)
  2. Level-wise normalized bid-ask spreads (Levels 1 to 20)
  3. Order Book Imbalance (OBI) at depths k ∈ {1, 2, 5, 10, 20}
  4. Order Flow Imbalance (OFI) tracking queue delta transitions
  5. Cumulative depth volumes & volume imbalance ratios
  6. Volume-weighted price pressures (bid and ask sides)
  7. Multi-horizon realized volatilities (10s, 30s, 60s, 300s)
  8. Trade flow signals: TFI (10s), VPIN-lite (toxicity), Kyle's Lambda proxy
  9. Scale-invariant raw LOB matrix (80 features: 20 levels of relative prices & raw quantities)
"""

import logging
from typing import Optional, List, Dict
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class ExpandedFeatureFoundry:
    """Computes 128 advanced microstructure features from raw LOB snapshots."""

    def __init__(
        self,
        depth_levels: int = 20,
        obi_depths: Optional[List[int]] = None,
        vol_windows_steps: Optional[List[int]] = None,
    ):
        self.depth_levels = depth_levels
        self.obi_depths = obi_depths or [1, 2, 5, 10, 20]  # 5 OBI depths
        self.vol_windows_steps = vol_windows_steps or [100, 300, 600, 3000]  # 10s, 30s, 60s, 300s
        self.eps = 1e-10

    def compute_all_features(
        self,
        depth_df: pd.DataFrame,
        trades_df: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """
        Compute all 128 microstructure features from raw depth and optional trades.
        
        Args:
            depth_df: DataFrame containing columns:
                timestamp, bid_price_1..20, bid_qty_1..20, ask_price_1..20, ask_qty_1..20
            trades_df: Optional DataFrame with trade executions.
            
        Returns:
            DataFrame containing 'timestamp', 'mid_price', and exactly 128 feature columns.
        """
        cols_dict = {}
        cols_dict["timestamp"] = depth_df["timestamp"].values

        # 1. Base Prices & Mid-Prices
        bid_p1 = depth_df["bid_price_1"].values.astype(np.float64)
        ask_p1 = depth_df["ask_price_1"].values.astype(np.float64)
        bid_q1 = depth_df["bid_qty_1"].values.astype(np.float64)
        ask_q1 = depth_df["ask_qty_1"].values.astype(np.float64)

        mid_price = (bid_p1 + ask_p1) / 2.0
        cols_dict["mid_price"] = mid_price

        # 2. Micro-Price (Volume-Weighted Level 1) (1 feature)
        micro_price_l1 = (bid_q1 * ask_p1 + ask_q1 * bid_p1) / (bid_q1 + ask_q1 + self.eps)
        cols_dict["micro_price_dev"] = (micro_price_l1 - mid_price) / (mid_price + self.eps)

        # 3. Micro-Price Level 5 (Multi-level weighted mid) (1 feature)
        bid_w_sum5 = np.zeros(len(depth_df), dtype=np.float64)
        ask_w_sum5 = np.zeros(len(depth_df), dtype=np.float64)
        bid_q_sum5 = np.zeros(len(depth_df), dtype=np.float64)
        ask_q_sum5 = np.zeros(len(depth_df), dtype=np.float64)

        for i in range(1, 6):
            bid_w_sum5 += depth_df[f"bid_qty_{i}"].values * depth_df[f"bid_price_{i}"].values
            ask_w_sum5 += depth_df[f"ask_qty_{i}"].values * depth_df[f"ask_price_{i}"].values
            bid_q_sum5 += depth_df[f"bid_qty_{i}"].values
            ask_q_sum5 += depth_df[f"ask_qty_{i}"].values

        micro_price_l5 = (bid_w_sum5 + ask_w_sum5) / (bid_q_sum5 + ask_q_sum5 + self.eps)
        cols_dict["micro_price_l5_dev"] = (micro_price_l5 - mid_price) / (mid_price + self.eps)

        # 4. Spreads Across All 20 Levels (20 features)
        for i in range(1, self.depth_levels + 1):
            sp_i = (depth_df[f"ask_price_{i}"].values - depth_df[f"bid_price_{i}"].values) / (mid_price + self.eps)
            cols_dict[f"spread_l{i}"] = np.maximum(sp_i, 0.0)

        # 5. Order Book Imbalance (OBI) at Depths {1, 2, 5, 10, 20} (5 features)
        for k in self.obi_depths:
            b_vol = sum(depth_df[f"bid_qty_{i}"].values for i in range(1, k + 1))
            a_vol = sum(depth_df[f"ask_qty_{i}"].values for i in range(1, k + 1))
            cols_dict[f"obi_{k}"] = np.clip((b_vol - a_vol) / (b_vol + a_vol + self.eps), -1.0, 1.0)

        # 6. Order Flow Imbalance (OFI) (1 feature)
        cols_dict["ofi_l1"] = self._compute_ofi(bid_p1, ask_p1, bid_q1, ask_q1)

        # 7. Volume Imbalance Ratio & Totals (3 features)
        tot_b_vol = sum(depth_df[f"bid_qty_{i}"].values for i in range(1, self.depth_levels + 1))
        tot_a_vol = sum(depth_df[f"ask_qty_{i}"].values for i in range(1, self.depth_levels + 1))
        cols_dict["vol_ratio_total"] = np.maximum(tot_b_vol / (tot_a_vol + self.eps), 0.0)
        cols_dict["tot_bid_vol"] = tot_b_vol
        cols_dict["tot_ask_vol"] = tot_a_vol

        # 8. Cumulative Depth Volumes at Depths {2, 5, 10} for Bid and Ask (6 features)
        for d in [2, 5, 10]:
            cols_dict[f"cum_bid_vol_{d}"] = sum(depth_df[f"bid_qty_{i}"].values for i in range(1, d + 1))
            cols_dict[f"cum_ask_vol_{d}"] = sum(depth_df[f"ask_qty_{i}"].values for i in range(1, d + 1))

        # 9. Volume-Weighted Price Pressures (2 features)
        cols_dict["bid_pressure"] = self._price_pressure(depth_df, mid_price, "bid")
        cols_dict["ask_pressure"] = self._price_pressure(depth_df, mid_price, "ask")

        # 10. Multi-Horizon Realized Volatilities (4 features)
        returns = np.zeros(len(mid_price), dtype=np.float64)
        returns[1:] = (mid_price[1:] - mid_price[:-1]) / (mid_price[:-1] + self.eps)
        ret_series = pd.Series(returns)

        for w in self.vol_windows_steps:
            cols_dict[f"vol_{w}ticks"] = ret_series.rolling(window=w, min_periods=1).std().fillna(0.0).values

        # 11. Trade Flow Features: TFI, VPIN-lite, Kyle's Lambda (3 features)
        if trades_df is not None and len(trades_df) > 0:
            trade_signals = self._compute_trade_features(depth_df["timestamp"].values, trades_df, mid_price)
            for k, v in trade_signals.items():
                cols_dict[k] = v
        else:
            cols_dict["tfi_10s"] = np.zeros(len(depth_df), dtype=np.float64)
            cols_dict["vpin_lite"] = np.zeros(len(depth_df), dtype=np.float64)
            cols_dict["kyles_lambda"] = np.zeros(len(depth_df), dtype=np.float64)

        # 12. Mid-Price Returns Over Horizons {1, 5} (2 features)
        cols_dict["mid_return_1tick"] = ret_series.fillna(0.0).values
        ret_5 = np.zeros(len(mid_price), dtype=np.float64)
        ret_5[5:] = (mid_price[5:] - mid_price[:-5]) / (mid_price[:-5] + self.eps)
        cols_dict["mid_return_5ticks"] = ret_5

        # 13. Scale-Invariant Raw LOB Matrix (80 features: 20 levels * 4)
        for i in range(1, self.depth_levels + 1):
            cols_dict[f"rel_bid_p_{i}"] = depth_df[f"bid_price_{i}"].values / (mid_price + self.eps)
            cols_dict[f"rel_ask_p_{i}"] = depth_df[f"ask_price_{i}"].values / (mid_price + self.eps)
            cols_dict[f"raw_bid_q_{i}"] = depth_df[f"bid_qty_{i}"].values.astype(np.float64)
            cols_dict[f"raw_ask_q_{i}"] = depth_df[f"ask_qty_{i}"].values.astype(np.float64)

        # Build DataFrame in one shot to avoid fragmentation
        features = pd.DataFrame(cols_dict, index=depth_df.index)

        # Verify feature count
        feature_cols = [c for c in features.columns if c not in ("timestamp", "mid_price")]
        assert len(feature_cols) == 128, f"Expected 128 features, but got {len(feature_cols)}: {feature_cols}"

        return features

    def _compute_ofi(self, bid_p: np.ndarray, ask_p: np.ndarray, bid_q: np.ndarray, ask_q: np.ndarray) -> np.ndarray:
        """Compute Level 1 Order Flow Imbalance."""
        n = len(bid_p)
        ofi = np.zeros(n, dtype=np.float64)
        for t in range(1, n):
            if bid_p[t] > bid_p[t-1]:
                i_bid = bid_q[t]
            elif bid_p[t] == bid_p[t-1]:
                i_bid = bid_q[t] - bid_q[t-1]
            else:
                i_bid = -bid_q[t-1]

            if ask_p[t] > ask_p[t-1]:
                i_ask = -ask_q[t-1]
            elif ask_p[t] == ask_p[t-1]:
                i_ask = ask_q[t] - ask_q[t-1]
            else:
                i_ask = ask_q[t]

            ofi[t] = i_bid - i_ask
        return ofi

    def _price_pressure(self, df: pd.DataFrame, mid_p: np.ndarray, side: str) -> np.ndarray:
        """Volume-weighted average distance from mid-price."""
        weighted_dists = np.zeros(len(df), dtype=np.float64)
        total_vols = np.zeros(len(df), dtype=np.float64)
        for i in range(1, self.depth_levels + 1):
            p = df[f"{side}_price_{i}"].values.astype(np.float64)
            q = df[f"{side}_qty_{i}"].values.astype(np.float64)
            dist = np.abs(p - mid_p) / (mid_p + self.eps)
            weighted_dists += dist * q
            total_vols += q
        return np.where(total_vols > 0, weighted_dists / (total_vols + self.eps), 0.0)

    def _compute_trade_features(
        self,
        timestamps: np.ndarray,
        trades_df: pd.DataFrame,
        mid_p: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """Compute trade flow imbalance, toxicity (VPIN), and Kyle's lambda proxy."""
        t_times = trades_df["timestamp"].values
        t_qty = trades_df["quantity"].values.astype(np.float64)
        is_buyer_maker = trades_df["is_buyer_maker"].values
        signed_v = np.where(is_buyer_maker, -t_qty, t_qty)

        n = len(timestamps)
        tfi = np.zeros(n, dtype=np.float64)
        vpin = np.zeros(n, dtype=np.float64)
        kyle = np.zeros(n, dtype=np.float64)

        order = np.argsort(t_times)
        t_times = t_times[order]
        t_qty = t_qty[order]
        signed_v = signed_v[order]

        left_idx = np.searchsorted(t_times, timestamps - 10000, side='left')
        right_idx = np.searchsorted(t_times, timestamps, side='right')

        cum_qty = np.concatenate([[0.0], np.cumsum(t_qty)])
        cum_signed = np.concatenate([[0.0], np.cumsum(signed_v)])

        v_tot = cum_qty[right_idx] - cum_qty[left_idx]
        v_signed = cum_signed[right_idx] - cum_signed[left_idx]

        mask = v_tot > 0
        tfi[mask] = v_signed[mask] / (v_tot[mask] + self.eps)
        vpin[mask] = np.abs(v_signed[mask]) / (v_tot[mask] + self.eps)

        lag = 100  # 10s at 100ms
        for i in range(lag, n):
            if np.abs(v_signed[i]) > 0:
                dp = (mid_p[i] - mid_p[i - lag]) / (mid_p[i - lag] + self.eps)
                kyle[i] = dp / (v_signed[i] + self.eps)

        return {"tfi_10s": tfi, "vpin_lite": vpin, "kyles_lambda": kyle}

    def get_feature_names(self) -> List[str]:
        """Return ordered list of all 128 feature column names."""
        names = [
            "micro_price_dev",
            "micro_price_l5_dev",
        ]
        # Spreads (20)
        for i in range(1, self.depth_levels + 1):
            names.append(f"spread_l{i}")

        # OBI (5: 1, 2, 5, 10, 20)
        for k in self.obi_depths:
            names.append(f"obi_{k}")

        # OFI (1)
        names.append("ofi_l1")

        # Totals & Imbalance (3)
        names.extend(["vol_ratio_total", "tot_bid_vol", "tot_ask_vol"])

        # Cumulative volumes (6)
        for d in [2, 5, 10]:
            names.extend([f"cum_bid_vol_{d}", f"cum_ask_vol_{d}"])

        # Pressures (2)
        names.extend(["bid_pressure", "ask_pressure"])

        # Volatilities (4)
        for w in self.vol_windows_steps:
            names.append(f"vol_{w}ticks")

        # Trade features (3)
        names.extend(["tfi_10s", "vpin_lite", "kyles_lambda"])

        # Returns (2)
        names.extend(["mid_return_1tick", "mid_return_5ticks"])

        # Raw LOB (80)
        for i in range(1, self.depth_levels + 1):
            names.extend([
                f"rel_bid_p_{i}",
                f"rel_ask_p_{i}",
                f"raw_bid_q_{i}",
                f"raw_ask_q_{i}",
            ])

        assert len(names) == 128, f"Expected 128 names, got {len(names)}"
        return names
