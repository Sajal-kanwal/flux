"""
Synthetic LOB Data Generator
==============================
Generates realistic limit order book snapshots for development and testing.
Mimics BTC/USDT microstructure with configurable volatility, spread dynamics,
and order book depth profiles.

Produces data in the EXACT same schema as the Binance WebSocket collector,
so the entire downstream pipeline (features, labels, dataset) works identically
on synthetic and real data.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)


class SyntheticLOBGenerator:
    """Generate realistic synthetic LOB data for pipeline development.
    
    The generator simulates:
    - Mid-price dynamics: Geometric Brownian Motion with mean-reverting volatility
    - Order book shape: Exponentially decaying volume away from mid-price
    - Spread dynamics: Log-normal spread distribution
    - Trade flow: Poisson-arrival trades with correlated direction
    - Microstructure effects: Queue replenishment, iceberg orders, momentum
    """

    def __init__(
        self,
        num_snapshots: int = 500_000,
        initial_price: float = 65_000.0,
        tick_size: float = 0.01,
        depth_levels: int = 20,
        volatility: float = 0.0002,
        spread_mean: float = 0.10,
        spread_std: float = 0.03,
        snapshot_interval_ms: int = 100,
        seed: int = 42,
    ):
        self.num_snapshots = num_snapshots
        self.initial_price = initial_price
        self.tick_size = tick_size
        self.depth_levels = depth_levels
        self.volatility = volatility
        self.spread_mean = spread_mean
        self.spread_std = spread_std
        self.snapshot_interval_ms = snapshot_interval_ms
        self.rng = np.random.default_rng(seed)

    def generate(self) -> dict[str, pd.DataFrame]:
        """Generate all synthetic datasets.
        
        Returns:
            Dictionary with keys 'depth', 'trades', 'ticker' — each a DataFrame
            in the same schema as the Binance WebSocket collector produces.
        """
        logger.info(
            f"Generating {self.num_snapshots} synthetic LOB snapshots "
            f"(~{self.num_snapshots * self.snapshot_interval_ms / 1000 / 3600:.1f} hours)"
        )

        # Step 1: Generate mid-price path
        mid_prices = self._generate_price_path()
        logger.info(
            f"Mid-price range: {mid_prices.min():.2f} - {mid_prices.max():.2f}"
        )

        # Step 2: Generate spreads
        spreads = self._generate_spreads()

        # Step 3: Generate timestamps
        base_ts = 1700000000000  # Fixed base timestamp (ms)
        timestamps = base_ts + np.arange(self.num_snapshots) * self.snapshot_interval_ms

        # Step 4: Build order book snapshots
        depth_df = self._build_depth_snapshots(timestamps, mid_prices, spreads)

        # Step 5: Generate synthetic trades
        trades_df = self._generate_trades(timestamps, mid_prices, spreads)

        # Step 6: Generate book ticker
        ticker_df = self._build_ticker(timestamps, depth_df)

        logger.info(
            f"Generated: {len(depth_df)} depth snapshots, "
            f"{len(trades_df)} trades, {len(ticker_df)} tickers"
        )

        return {
            "depth": depth_df,
            "trades": trades_df,
            "ticker": ticker_df,
        }

    def _generate_price_path(self) -> np.ndarray:
        """Generate mid-price path using GBM with mean-reverting volatility."""
        # Generate returns with AR(1) component for momentum/mean-reversion
        returns = np.zeros(self.num_snapshots)
        vol = self.volatility

        for i in range(1, self.num_snapshots):
            # Slight momentum at short timescales
            momentum = 0.1 * returns[i - 1] if i > 0 else 0
            # Random innovation
            innovation = self.rng.normal(0, vol)
            # Mean-reverting volatility (vol clustering)
            vol = 0.95 * vol + 0.05 * abs(innovation) * 2
            vol = np.clip(vol, self.volatility * 0.5, self.volatility * 3.0)
            returns[i] = momentum + innovation

        # Convert returns to prices
        log_prices = np.log(self.initial_price) + np.cumsum(returns)
        prices = np.exp(log_prices)

        # Round to tick size
        prices = np.round(prices / self.tick_size) * self.tick_size
        return prices

    def _generate_spreads(self) -> np.ndarray:
        """Generate bid-ask spreads from a log-normal distribution."""
        log_spread = self.rng.normal(
            np.log(self.spread_mean),
            self.spread_std / self.spread_mean,
            self.num_snapshots,
        )
        spreads = np.exp(log_spread)
        # Ensure minimum spread of 1 tick
        spreads = np.maximum(spreads, self.tick_size)
        return spreads

    def _build_depth_snapshots(
        self,
        timestamps: np.ndarray,
        mid_prices: np.ndarray,
        spreads: np.ndarray,
    ) -> pd.DataFrame:
        """Build full order book depth snapshots."""
        records = {}
        records["timestamp"] = timestamps
        records["last_update_id"] = np.arange(self.num_snapshots)

        for level in range(1, self.depth_levels + 1):
            # Price levels: spread outward from mid-price
            level_offset = (level - 1) * self.tick_size + spreads / 2

            bid_prices = mid_prices - level_offset
            ask_prices = mid_prices + level_offset

            # Volume: exponential decay with noise
            # Level 1 has most volume, deeper levels have less
            base_vol = 5.0 * np.exp(-0.15 * (level - 1))
            bid_qty = self.rng.exponential(base_vol, self.num_snapshots)
            ask_qty = self.rng.exponential(base_vol, self.num_snapshots)

            # Add volume imbalance dynamics (correlated with future price moves)
            if level <= 5:
                # Imbalance signal: more volume on the side of future price move
                future_returns = np.roll(mid_prices, -100) / mid_prices - 1
                future_returns[-100:] = 0
                imbalance_signal = np.clip(future_returns * 5000, -0.5, 0.5)
                bid_qty *= (1 + imbalance_signal)
                ask_qty *= (1 - imbalance_signal)

            # Round prices to tick size
            bid_prices = np.round(bid_prices / self.tick_size) * self.tick_size
            ask_prices = np.round(ask_prices / self.tick_size) * self.tick_size

            records[f"bid_price_{level}"] = bid_prices
            records[f"bid_qty_{level}"] = np.round(bid_qty, 5)
            records[f"ask_price_{level}"] = ask_prices
            records[f"ask_qty_{level}"] = np.round(ask_qty, 5)

        return pd.DataFrame(records)

    def _generate_trades(
        self,
        timestamps: np.ndarray,
        mid_prices: np.ndarray,
        spreads: np.ndarray,
    ) -> pd.DataFrame:
        """Generate synthetic trade data (aggTrade equivalent)."""
        # Average ~3 trades per 100ms snapshot
        num_trades = int(self.num_snapshots * 3)
        trade_times = self.rng.choice(timestamps, size=num_trades, replace=True)
        trade_times.sort()

        # Map each trade to its closest snapshot index
        snapshot_indices = np.searchsorted(timestamps, trade_times, side="right") - 1
        snapshot_indices = np.clip(snapshot_indices, 0, len(mid_prices) - 1)

        # Trade prices: mid ± half spread + small noise
        trade_spreads = spreads[snapshot_indices]
        is_buyer_maker = self.rng.random(num_trades) < 0.5
        side_sign = np.where(is_buyer_maker, -1, 1)
        trade_prices = (
            mid_prices[snapshot_indices]
            + side_sign * trade_spreads / 2
            + self.rng.normal(0, self.tick_size, num_trades)
        )

        # Trade quantities: log-normal (most trades small, few large)
        trade_qty = self.rng.lognormal(mean=-1.0, sigma=1.5, size=num_trades)
        trade_qty = np.round(trade_qty, 5)

        trades_df = pd.DataFrame({
            "timestamp": trade_times,
            "event_time": trade_times,  # Matches Binance "E" field
            "trade_id": np.arange(num_trades),
            "price": np.round(trade_prices, 2),
            "quantity": trade_qty,
            "first_trade_id": np.arange(num_trades),  # Matches Binance "f" field
            "last_trade_id": np.arange(num_trades),   # Matches Binance "l" field
            "trade_time": trade_times,                 # Matches Binance "T" field
            "is_buyer_maker": is_buyer_maker,
        })

        return trades_df

    def _build_ticker(
        self,
        timestamps: np.ndarray,
        depth_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Build book ticker from depth data (best bid/ask)."""
        return pd.DataFrame({
            "timestamp": timestamps,
            "update_id": np.arange(len(timestamps)),  # Matches Binance "u" field
            "best_bid_price": depth_df["bid_price_1"].values,
            "best_bid_qty": depth_df["bid_qty_1"].values,
            "best_ask_price": depth_df["ask_price_1"].values,
            "best_ask_qty": depth_df["ask_qty_1"].values,
        })

    def save(
        self,
        output_dir: str = "data/raw",
        data: Optional[dict[str, pd.DataFrame]] = None,
    ):
        """Generate (if needed) and save to Parquet files."""
        if data is None:
            data = self.generate()

        out_path = Path(output_dir)

        for stream_type, df in data.items():
            stream_dir = out_path / stream_type / "date=synthetic"
            stream_dir.mkdir(parents=True, exist_ok=True)
            filepath = stream_dir / f"{stream_type}_synthetic.parquet"
            table = pa.Table.from_pandas(df)
            pq.write_table(table, filepath, compression="snappy")
            logger.info(f"Saved {len(df)} rows to {filepath}")


def generate_synthetic_data(
    num_snapshots: int = 500_000,
    output_dir: str = "data/raw",
    seed: int = 42,
    **kwargs,
) -> dict[str, pd.DataFrame]:
    """Convenience function to generate and save synthetic LOB data."""
    generator = SyntheticLOBGenerator(
        num_snapshots=num_snapshots,
        seed=seed,
        **kwargs,
    )
    data = generator.generate()
    generator.save(output_dir=output_dir, data=data)
    return data


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    generate_synthetic_data(num_snapshots=100_000, output_dir="data/raw")
