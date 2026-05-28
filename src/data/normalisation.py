"""
Rolling Normalisation (No Data Leakage)
=========================================
Normalises features using ONLY past data at each timestep:

- Prices: divided by contemporaneous mid-price (scale invariant)
- Quantities: rolling z-score with 1-hour lookback (mean/std from past only)

CRITICAL: Never use global mean/std — they encode future distribution info.
"""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class RollingNormaliser:
    """Apply leakage-free normalisation to LOB features.
    
    Two modes:
      1. mid_price_relative: divide by contemporaneous mid-price
      2. rolling_zscore: (x - rolling_mean) / rolling_std
    
    Rolling statistics use a backward-looking window only.
    """

    def __init__(
        self,
        rolling_window_steps: int = 36_000,  # 1 hour at 100ms = 36000 steps
        min_periods: int = 100,
    ):
        """
        Args:
            rolling_window_steps: Number of past steps for rolling stats.
            min_periods: Minimum observations required for rolling stats.
                         Before this, use expanding window.
        """
        self.rolling_window_steps = rolling_window_steps
        self.min_periods = min_periods

    def normalise(
        self,
        features_df: pd.DataFrame,
        price_columns: list[str] = None,
        quantity_columns: list[str] = None,
        mid_price: np.ndarray = None,
    ) -> pd.DataFrame:
        """Normalise features in-place (returns a copy).
        
        Args:
            features_df: DataFrame with all features.
            price_columns: Columns to normalise by mid-price.
            quantity_columns: Columns to z-score with rolling stats.
            mid_price: Mid-price array (required if price_columns given).
            
        Returns:
            Normalised DataFrame (copy of input).
        """
        df = features_df.copy()

        # Normalise price columns by mid-price
        if price_columns and mid_price is not None:
            for col in price_columns:
                if col in df.columns:
                    df[col] = df[col].values / mid_price
            logger.info(f"Normalised {len(price_columns)} price columns by mid-price")

        # Z-score quantity columns with rolling stats — vectorised block operation.
        # Instead of 4 rolling passes per column (slow), we compute mean and std
        # for ALL columns simultaneously in just 2 block passes, which is ~10-20x
        # faster on large datasets (800k+ rows).
        if quantity_columns:
            valid_qty_cols = [c for c in quantity_columns if c in df.columns]

            if valid_qty_cols:
                block = df[valid_qty_cols]

                # Two block rolling passes (mean + std) instead of 4N individual passes
                roller = block.rolling(
                    window=self.rolling_window_steps,
                    min_periods=self.min_periods,
                )
                rolling_mean = roller.mean()
                rolling_std  = roller.std().replace(0, 1.0)

                # Expanding fallback for warm-up period (first min_periods steps)
                expander = block.expanding(min_periods=1)
                expanding_mean = expander.mean()
                expanding_std  = expander.std().replace(0, 1.0)

                # Fill NaN (early rows) with expanding stats, use rolling for rest
                final_mean = rolling_mean.fillna(expanding_mean)
                final_std  = rolling_std.fillna(expanding_std)

                # Vectorised z-score across all columns at once
                df[valid_qty_cols] = (block - final_mean) / final_std

                normalised_count = len(valid_qty_cols)
            else:
                normalised_count = 0

            logger.info(
                f"Z-scored {normalised_count} quantity columns "
                f"(rolling window={self.rolling_window_steps} steps)"
            )

        # Replace inf/nan with 0
        df = df.replace([np.inf, -np.inf], 0.0)
        df = df.fillna(0.0)

        return df

    def get_price_columns(self, depth_levels: int = 20) -> list[str]:
        """Return list of price feature column names."""
        cols = []
        for i in range(1, depth_levels + 1):
            cols.extend([f"raw_bid_price_{i}", f"raw_ask_price_{i}"])
        return cols

    def get_quantity_columns(self, depth_levels: int = 20) -> list[str]:
        """Return list of quantity feature column names."""
        cols = []
        for i in range(1, depth_levels + 1):
            cols.extend([f"raw_bid_qty_{i}", f"raw_ask_qty_{i}"])
        cols.extend(["bid_vol_total", "ask_vol_total"])
        return cols
