"""
Parquet Data Loader
=====================
Loads real Binance data from date-partitioned Parquet files collected by
the WebSocket collector and merges the three asynchronous streams into a
single timeline aligned to the depth snapshot cadence.

Output Schema:
  Returns a dict {"depth": DataFrame, "trades": DataFrame} that is
  identical to what SyntheticLOBGenerator.generate() returns, so the
  entire downstream pipeline (features, labels, normalisation, dataset)
  works without modification.

Usage:
    loader = ParquetLoader(raw_dir="data/raw")
    data = loader.load()
    depth_df = data["depth"]
    trades_df = data["trades"]
"""

import glob
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


class ParquetLoader:
    """Load and merge real Binance LOB data from Parquet files.

    The collector writes three separate streams to disk:
      - depth/   — LOB snapshots every 100ms (the master clock)
      - trades/  — aggregated trades (event-driven, asynchronous)
      - ticker/  — best bid/ask updates (event-driven, asynchronous)

    This loader:
      1. Recursively reads all .parquet files in each stream directory.
      2. De-duplicates and sorts by timestamp.
      3. Returns DataFrames in the same schema as SyntheticLOBGenerator
         so the downstream pipeline works identically.
    """

    def __init__(self, raw_dir: str = "data/raw"):
        self.raw_dir = Path(raw_dir)

    def load(self) -> dict[str, pd.DataFrame]:
        """Load all available data.

        Returns:
            Dictionary with keys 'depth' and 'trades', matching
            the SyntheticLOBGenerator output contract.
        """
        depth_df = self._load_stream("depth")
        trades_df = self._load_stream("trades")
        ticker_df = self._load_stream("ticker")

        if depth_df.empty:
            raise FileNotFoundError(
                f"No depth data found in {self.raw_dir / 'depth'}. "
                "Run the collector first: python -m src.data.collector"
            )

        # Sort all streams by timestamp (critical for temporal ordering)
        depth_df = depth_df.sort_values("timestamp").reset_index(drop=True)

        if not trades_df.empty:
            trades_df = trades_df.sort_values("timestamp").reset_index(drop=True)
        else:
            logger.warning("No trade data found — trade_flow_imbalance will be zero.")
            # Create an empty DataFrame with the expected schema
            trades_df = pd.DataFrame(columns=[
                "timestamp", "event_time", "trade_id", "price",
                "quantity", "first_trade_id", "last_trade_id",
                "trade_time", "is_buyer_maker",
            ])

        logger.info(
            f"Loaded real data: "
            f"{len(depth_df):,} depth snapshots, "
            f"{len(trades_df):,} trades, "
            f"{len(ticker_df):,} tickers"
        )

        # Log time span
        if len(depth_df) > 0:
            start_ts = depth_df["timestamp"].iloc[0]
            end_ts = depth_df["timestamp"].iloc[-1]
            duration_s = (end_ts - start_ts) / 1000
            logger.info(
                f"Time span: {duration_s:.0f}s "
                f"({duration_s / 3600:.2f} hours)"
            )

        return {
            "depth": depth_df,
            "trades": trades_df,
            "ticker": ticker_df,
        }

    def _load_stream(self, stream_name: str) -> pd.DataFrame:
        """Load all parquet files for a given stream.

        Handles the date-partitioned directory structure:
          data/raw/{stream}/date=YYYY-MM-DD/*.parquet
        """
        stream_dir = self.raw_dir / stream_name
        if not stream_dir.exists():
            logger.warning(f"Stream directory not found: {stream_dir}")
            return pd.DataFrame()

        # Find all parquet files recursively
        pattern = str(stream_dir / "**" / "*.parquet")
        files = sorted(glob.glob(pattern, recursive=True))

        if not files:
            logger.warning(f"No parquet files found in {stream_dir}")
            return pd.DataFrame()

        logger.info(f"Loading {len(files)} {stream_name} files...")

        # Read and concatenate all files
        dfs = []
        for filepath in files:
            try:
                df = pd.read_parquet(filepath)
                dfs.append(df)
            except Exception as e:
                logger.warning(f"Failed to read {filepath}: {e}")
                continue

        if not dfs:
            return pd.DataFrame()

        combined = pd.concat(dfs, ignore_index=True)

        # Drop exact duplicates (can happen from overlapping buffer flushes)
        if "timestamp" in combined.columns:
            initial_len = len(combined)
            combined = combined.drop_duplicates(subset=["timestamp"], keep="first")
            dropped = initial_len - len(combined)
            if dropped > 0:
                logger.info(f"Dropped {dropped} duplicate {stream_name} rows")

        logger.info(f"  {stream_name}: {len(combined):,} rows from {len(files)} files")
        return combined

    def get_summary(self) -> dict:
        """Return a summary of available data without loading it all into memory."""
        summary = {}
        for stream in ["depth", "trades", "ticker"]:
            stream_dir = self.raw_dir / stream
            if not stream_dir.exists():
                summary[stream] = {"files": 0, "dates": []}
                continue

            files = sorted(glob.glob(
                str(stream_dir / "**" / "*.parquet"), recursive=True
            ))
            dates = sorted(set(
                Path(f).parent.name.replace("date=", "")
                for f in files
            ))
            summary[stream] = {"files": len(files), "dates": dates}

        return summary
