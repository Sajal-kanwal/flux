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

        # Z-score quantity columns with rolling stats
        if quantity_columns:
            normalised_count = 0
            for col in quantity_columns:
                if col in df.columns:
                    series = df[col]
                    rolling_mean = series.rolling(
                        window=self.rolling_window_steps,
                        min_periods=self.min_periods,
                    ).mean()
                    rolling_std = series.rolling(
                        window=self.rolling_window_steps,
                        min_periods=self.min_periods,
                    ).std()

                    # Avoid division by zero
                    rolling_std = rolling_std.replace(0, 1.0)

                    # For the first min_periods steps, use expanding window
                    expanding_mean = series.expanding(min_periods=1).mean()
                    expanding_std = series.expanding(min_periods=1).std().replace(0, 1.0)

                    # Use expanding for early steps, rolling for rest
                    final_mean = rolling_mean.fillna(expanding_mean)
                    final_std = rolling_std.fillna(expanding_std)

                    df[col] = (series - final_mean) / final_std
                    normalised_count += 1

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
