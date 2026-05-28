"""
Synthetic LOB Data Generator — Production-Grade Multi-Regime Simulator
=========================================================================
Generates high-fidelity, large-scale Limit Order Book data for training
the LOB-Transformer model. Designed to cover diverse market regimes so the
model generalizes well across real-world conditions.

Market Regimes Simulated:
  1. Bull Run      — Sustained upward trend with momentum
  2. Bear Market   — Sustained downward trend with capitulation spikes
  3. Sideways Chop — Mean-reverting price action, compressed spreads
  4. Flash Crash   — Sudden violent drop followed by partial recovery
  5. High Vol      — Erratic, volatility-clustered price action (GARCH-like)

Signal injection ensures OBI, volume imbalance, and trade flow features
are genuinely *predictive* of upcoming price direction, giving the VSN
real signal to latch onto rather than pure noise.

Produces data in the EXACT same schema as the Binance WebSocket collector.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Regime definitions
# ─────────────────────────────────────────────────────────────────────────────
REGIMES = {
    "bull": {
        "drift": 2e-5,         # Positive per-step drift
        "volatility": 0.00018,
        "momentum": 0.25,      # Stronger momentum
        "spread_mean": 0.08,
        "spread_std": 0.02,
        "vol_skew": 0.15,      # Bid-side volume favoured → up pressure
    },
    "bear": {
        "drift": -2e-5,
        "volatility": 0.00022,
        "momentum": 0.20,
        "spread_mean": 0.14,
        "spread_std": 0.04,
        "vol_skew": -0.15,     # Ask-side volume favoured → down pressure
    },
    "sideways": {
        "drift": 0.0,
        "volatility": 0.00010,
        "momentum": -0.05,     # Slight mean-reversion
        "spread_mean": 0.07,
        "spread_std": 0.015,
        "vol_skew": 0.0,
    },
    "flash_crash": {
        "drift": -1.5e-4,      # Very aggressive down move
        "volatility": 0.00080,
        "momentum": 0.40,      # Strong momentum during crash
        "spread_mean": 0.50,   # Spreads blow out
        "spread_std": 0.20,
        "vol_skew": -0.40,
    },
    "high_vol": {
        "drift": 0.0,
        "volatility": 0.00040,
        "momentum": 0.10,
        "spread_mean": 0.20,
        "spread_std": 0.08,
        "vol_skew": 0.0,
    },
}

# How many snapshots each regime lasts and how often it appears
# Format: (regime_name, weight)
REGIME_SCHEDULE = [
    ("bull",        0.25),
    ("sideways",    0.30),
    ("bear",        0.20),
    ("high_vol",    0.15),
    ("flash_crash", 0.10),
]


class SyntheticLOBGenerator:
    """
    High-fidelity synthetic LOB generator with multi-regime simulation.

    The generator stitches together multiple market regimes to ensure the
    trained model sees bull runs, bear markets, sideways chop, and flash
    crashes — all within a single dataset — greatly improving generalization.

    Signal injection: volume imbalance at levels 1-5 is deliberately
    correlated with future price direction so the VSN has genuine signal
    to select. The correlation is calibrated to be realistic (≈0.15 IC),
    not artificially perfect.
    """

    def __init__(
        self,
        num_snapshots: int = 800_000,
        initial_price: float = 65_000.0,
        tick_size: float = 0.01,
        depth_levels: int = 20,
        snapshot_interval_ms: int = 100,
        lookahead_steps: int = 100,       # For signal injection calibration
        signal_ic: float = 0.15,          # Information coefficient (0=noise, 1=perfect)
        seed: int = 42,
    ):
        self.num_snapshots = num_snapshots
        self.initial_price = initial_price
        self.tick_size = tick_size
        self.depth_levels = depth_levels
        self.snapshot_interval_ms = snapshot_interval_ms
        self.lookahead_steps = lookahead_steps
        self.signal_ic = signal_ic
        self.rng = np.random.default_rng(seed)

        logger.info(
            f"SyntheticLOBGenerator initialized: "
            f"{num_snapshots:,} snapshots | "
            f"~{num_snapshots * snapshot_interval_ms / 1000 / 3600:.1f}h of market data"
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────────

    def generate(self) -> dict[str, pd.DataFrame]:
        """
        Generate all synthetic datasets.

        Returns:
            dict with keys 'depth', 'trades', 'ticker' — each a DataFrame
            in the same schema as the Binance WebSocket collector.
        """
        logger.info("Step 1/6: Building regime schedule...")
        regime_sequence = self._build_regime_sequence()

        logger.info("Step 2/6: Generating multi-regime price path...")
        mid_prices, spreads, vol_skews = self._generate_multi_regime_path(regime_sequence)

        logger.info("Step 3/6: Building timestamps...")
        base_ts = 1_700_000_000_000  # Fixed base (ms)
        timestamps = base_ts + np.arange(self.num_snapshots) * self.snapshot_interval_ms

        logger.info("Step 4/6: Computing future returns for signal injection...")
        future_returns = self._compute_future_returns(mid_prices)

        logger.info("Step 5/6: Building depth snapshots...")
        depth_df = self._build_depth_snapshots(timestamps, mid_prices, spreads, vol_skews, future_returns)

        logger.info("Step 6/6: Generating trades and ticker...")
        trades_df = self._generate_trades(timestamps, mid_prices, spreads)
        ticker_df = self._build_ticker(timestamps, depth_df)

        price_min, price_max = mid_prices.min(), mid_prices.max()
        logger.info(
            f"Generation complete. "
            f"Price range: ${price_min:,.2f} – ${price_max:,.2f} | "
            f"Depth rows: {len(depth_df):,} | Trades: {len(trades_df):,}"
        )

        return {"depth": depth_df, "trades": trades_df, "ticker": ticker_df}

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
            logger.info(f"  Saved {len(df):,} rows → {filepath}")

    # ─────────────────────────────────────────────────────────────────────────
    # Regime orchestration
    # ─────────────────────────────────────────────────────────────────────────

    def _build_regime_sequence(self) -> np.ndarray:
        """
        Assign a regime label to every snapshot.
        Regimes persist for 5–30 minute blocks (3,000–18,000 snapshots at 100ms).
        """
        names = [r[0] for r in REGIME_SCHEDULE]
        weights = np.array([r[1] for r in REGIME_SCHEDULE])
        weights /= weights.sum()

        regime_seq = np.empty(self.num_snapshots, dtype="U12")
        idx = 0
        while idx < self.num_snapshots:
            # Pick a regime weighted by its probability
            regime = self.rng.choice(names, p=weights)
            # Block length: 5–30 minutes of 100ms ticks
            block_len = int(self.rng.integers(3_000, 18_000))
            end = min(idx + block_len, self.num_snapshots)
            regime_seq[idx:end] = regime
            idx = end

        counts = {r: (regime_seq == r).sum() for r in names}
        logger.info(f"  Regime distribution: { {k: f'{v:,}' for k, v in counts.items()} }")
        return regime_seq

    def _generate_multi_regime_path(
        self, regime_sequence: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate mid-price, spread, and vol_skew arrays that respect the
        per-snapshot regime labels. Uses GARCH-like volatility clustering
        within each regime block.
        """
        N = self.num_snapshots
        prices = np.zeros(N)
        spreads = np.zeros(N)
        vol_skews = np.zeros(N)

        prices[0] = self.initial_price
        current_vol = REGIMES["sideways"]["volatility"]

        for i in range(1, N):
            regime = regime_sequence[i]
            params = REGIMES[regime]

            # GARCH-like vol: 95% persistence + 5% shock update
            innovation = self.rng.normal(0, current_vol)
            current_vol = (
                0.95 * current_vol
                + 0.05 * abs(innovation) * 2
                + 0.001 * params["volatility"]  # Regime baseline pull
            )
            current_vol = np.clip(
                current_vol,
                params["volatility"] * 0.3,
                params["volatility"] * 4.0,
            )

            # Momentum component
            if i >= 2:
                prev_ret = (prices[i - 1] - prices[i - 2]) / prices[i - 2]
                momentum = params["momentum"] * prev_ret
            else:
                momentum = 0.0

            ret = params["drift"] + momentum + innovation
            prices[i] = prices[i - 1] * (1 + ret)

            # Flash crash bounce: partial recovery after a hard down
            if regime == "flash_crash" and i > 1:
                crash_depth = (prices[i] - prices[i - 1]) / prices[i - 1]
                if crash_depth < -0.005:
                    prices[i] = prices[i - 1] * (1 + crash_depth * 0.4)

            prices[i] = max(prices[i], 1.0)  # Price floor
            prices[i] = round(prices[i] / self.tick_size) * self.tick_size

            # Spread: log-normal + regime mean
            log_s = self.rng.normal(
                np.log(max(params["spread_mean"], self.tick_size)),
                params["spread_std"] / max(params["spread_mean"], 1e-6),
            )
            spreads[i] = max(np.exp(log_s), self.tick_size)

            # Vol skew for this regime (used in signal injection)
            # Add small noise so it's not perfectly correlated
            skew_noise = self.rng.normal(0, 0.05)
            vol_skews[i] = params["vol_skew"] + skew_noise

        spreads[0] = spreads[1]
        vol_skews[0] = vol_skews[1]
        return prices, spreads, vol_skews

    # ─────────────────────────────────────────────────────────────────────────
    # Signal injection
    # ─────────────────────────────────────────────────────────────────────────

    def _compute_future_returns(self, mid_prices: np.ndarray) -> np.ndarray:
        """
        Compute k-step-ahead returns for signal injection into OBI.
        The last `lookahead_steps` are set to 0 (no peeking into the future
        beyond the array boundary).
        """
        k = self.lookahead_steps
        future_returns = np.zeros(self.num_snapshots)
        future_returns[:-k] = (mid_prices[k:] - mid_prices[:-k]) / mid_prices[:-k]
        return future_returns

    # ─────────────────────────────────────────────────────────────────────────
    # Depth snapshot builder
    # ─────────────────────────────────────────────────────────────────────────

    def _build_depth_snapshots(
        self,
        timestamps: np.ndarray,
        mid_prices: np.ndarray,
        spreads: np.ndarray,
        vol_skews: np.ndarray,
        future_returns: np.ndarray,
    ) -> pd.DataFrame:
        """
        Build full 20-level order book depth snapshots.

        Signal Injection:
            At levels 1–5 (the most visible, liquid levels), bid and ask
            quantities are nudged toward the future price direction by a
            factor calibrated to match `self.signal_ic`. This makes OBI
            a genuinely predictive feature without being unrealistically perfect.
        """
        records: dict[str, np.ndarray] = {}
        records["timestamp"] = timestamps
        records["last_update_id"] = np.arange(self.num_snapshots)

        # Normalise future returns → predictive signal in [-1, 1]
        ret_std = np.std(future_returns[future_returns != 0]) + 1e-10
        raw_signal = np.clip(future_returns / (ret_std * 2), -1.0, 1.0)

        # Blend signal with noise to hit target IC
        # IC ≈ corr(injected_signal, future_return) = signal_ic
        noise = self.rng.standard_normal(self.num_snapshots)
        noise /= noise.std() + 1e-10
        alpha = self.signal_ic
        injected_signal = alpha * raw_signal + (1 - alpha) * noise
        injected_signal = np.clip(injected_signal, -1.0, 1.0)

        for level in range(1, self.depth_levels + 1):
            # Prices: spread outward from mid in half-spread increments
            half_spread = spreads / 2.0
            level_offset = half_spread + (level - 1) * self.tick_size

            bid_prices = np.round(
                (mid_prices - level_offset) / self.tick_size
            ) * self.tick_size
            ask_prices = np.round(
                (mid_prices + level_offset) / self.tick_size
            ) * self.tick_size

            # Base volume: exponential decay with depth + regime vol skew
            base_vol = 5.0 * np.exp(-0.12 * (level - 1))
            # Volume noise: log-normal so quantities are always positive
            bid_qty_base = self.rng.exponential(base_vol, self.num_snapshots)
            ask_qty_base = self.rng.exponential(base_vol, self.num_snapshots)

            # ── Signal injection only at the tight levels (1-5) ──────────────
            if level <= 5:
                # When injected_signal > 0 (future UP), add more bid volume
                # and reduce ask volume, simulating informed order flow.
                bid_boost = 1.0 + injected_signal * 0.60
                ask_boost = 1.0 - injected_signal * 0.60
                bid_qty = bid_qty_base * np.clip(bid_boost, 0.1, 3.0)
                ask_qty = ask_qty_base * np.clip(ask_boost, 0.1, 3.0)
            else:
                # Deeper levels: regime vol_skew only (weaker signal)
                regime_boost = 1.0 + vol_skews * 0.20
                bid_qty = bid_qty_base * np.clip(regime_boost, 0.1, 2.0)
                ask_qty = ask_qty_base * np.clip(1.0 / np.maximum(regime_boost, 0.1), 0.1, 2.0)

            records[f"bid_price_{level}"] = bid_prices
            records[f"bid_qty_{level}"]   = np.round(bid_qty, 5)
            records[f"ask_price_{level}"] = ask_prices
            records[f"ask_qty_{level}"]   = np.round(ask_qty, 5)

        return pd.DataFrame(records)

    # ─────────────────────────────────────────────────────────────────────────
    # Trades
    # ─────────────────────────────────────────────────────────────────────────

    def _generate_trades(
        self,
        timestamps: np.ndarray,
        mid_prices: np.ndarray,
        spreads: np.ndarray,
    ) -> pd.DataFrame:
        """Generate synthetic trade data (aggTrade-schema equivalent)."""
        num_trades = int(self.num_snapshots * 3)
        trade_times = self.rng.choice(timestamps, size=num_trades, replace=True)
        trade_times.sort()

        snapshot_indices = np.searchsorted(timestamps, trade_times, side="right") - 1
        snapshot_indices = np.clip(snapshot_indices, 0, len(mid_prices) - 1)

        trade_spreads = spreads[snapshot_indices]
        is_buyer_maker = self.rng.random(num_trades) < 0.5
        side_sign = np.where(is_buyer_maker, -1, 1)
        trade_prices = (
            mid_prices[snapshot_indices]
            + side_sign * trade_spreads / 2
            + self.rng.normal(0, self.tick_size, num_trades)
        )
        trade_qty = np.round(
            self.rng.lognormal(mean=-1.0, sigma=1.5, size=num_trades), 5
        )

        return pd.DataFrame({
            "timestamp":       trade_times,
            "event_time":      trade_times,
            "trade_id":        np.arange(num_trades),
            "price":           np.round(trade_prices, 2),
            "quantity":        trade_qty,
            "first_trade_id":  np.arange(num_trades),
            "last_trade_id":   np.arange(num_trades),
            "trade_time":      trade_times,
            "is_buyer_maker":  is_buyer_maker,
        })

    # ─────────────────────────────────────────────────────────────────────────
    # Ticker
    # ─────────────────────────────────────────────────────────────────────────

    def _build_ticker(
        self,
        timestamps: np.ndarray,
        depth_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Build book ticker from depth data (best bid/ask)."""
        return pd.DataFrame({
            "timestamp":      timestamps,
            "update_id":      np.arange(len(timestamps)),
            "best_bid_price": depth_df["bid_price_1"].values,
            "best_bid_qty":   depth_df["bid_qty_1"].values,
            "best_ask_price": depth_df["ask_price_1"].values,
            "best_ask_qty":   depth_df["ask_qty_1"].values,
        })


# ─────────────────────────────────────────────────────────────────────────────
# Convenience function
# ─────────────────────────────────────────────────────────────────────────────

def generate_synthetic_data(
    num_snapshots: int = 800_000,
    output_dir: str = "data/raw",
    seed: int = 42,
    **kwargs,
) -> dict[str, pd.DataFrame]:
    """Convenience function: generate, save, and return synthetic LOB data."""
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
    generate_synthetic_data(num_snapshots=800_000, output_dir="data/raw")
