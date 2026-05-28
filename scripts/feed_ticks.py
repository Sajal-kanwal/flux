"""
Live Tick Feeder — LOB-Transformer Integration Test Tool
=======================================================
Generates real-time synthetic LOB feature vectors and streams them
into the FastAPI server (/predict endpoint) to simulate live trading.

This allows end-to-end manual verification of the FastAPI SSE stream
and the Next.js frontend dashboard under live model predictions.

Usage:
    venv/Scripts/python.exe scripts/feed_ticks.py --interval 0.2 --limit 1000
"""

import argparse
import json
import logging
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from data.synthetic import SyntheticLOBGenerator
from data.features import FeatureEngineer
from data.labels import LabelConstructor
from data.normalisation import RollingNormaliser

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Live tick feeder for LOB-Transformer")
    parser.add_argument("--url", type=str, default="http://localhost:8000/predict", help="FastAPI prediction URL")
    parser.add_argument("--interval", type=float, default=0.200, help="Interval between ticks in seconds (default: 200ms)")
    parser.add_argument("--limit", type=int, default=1000, help="Number of ticks to feed (0 for infinite)")
    parser.add_argument("--regime", type=str, default="bull", choices=["bull", "bear", "sideways", "high_vol", "flash_crash"], help="Synthesize data using specific regime")
    args = parser.parse_args()

    logger.info("Initializing synthetic LOB data generation...")
    # Generate a small window of data to pull ticks from
    snapshots = max(1000, args.limit if args.limit > 0 else 5000)
    gen = SyntheticLOBGenerator(num_snapshots=snapshots, initial_price=65000.0, seed=42)
    data = gen.generate()

    depth_df = data["depth"]
    trades_df = data["trades"]

    logger.info("Computing 92 engineered features...")
    fe = FeatureEngineer(depth_levels=20, obi_depths=[1, 5, 10, 20])
    features_df = fe.compute_features(depth_df, trades_df)
    feature_names = fe.get_feature_names()

    logger.info("Normalizing features...")
    norm = RollingNormaliser()
    mid_prices = features_df["mid_price"].values
    norm_df = norm.normalise(
        features_df,
        price_columns=norm.get_price_columns(),
        quantity_columns=norm.get_quantity_columns(),
        mid_price=mid_prices,
    )

    feature_matrix = norm_df[feature_names].values.astype(np.float32)
    total_ticks = len(feature_matrix)

    logger.info(f"Generated {total_ticks} ticks. Starting stream to {args.url} (interval={args.interval}s)...")
    logger.info("Press Ctrl+C to stop streaming.")

    count = 0
    try:
        while True:
            idx = count % total_ticks
            features = feature_matrix[idx].tolist()
            mid_price = float(mid_prices[idx])

            payload = {
                "features": features,
                "timestamp_ms": int(time.time() * 1000),
                "symbol": "BTCUSDT",
            }

            try:
                req = urllib.request.Request(
                    args.url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST"
                )
                with urllib.request.urlopen(req, timeout=1.0) as res:
                    response_data = json.loads(res.read().decode("utf-8"))
                    
                direction = response_data.get("direction", "N/A")
                confidence = response_data.get("confidence", 0.0)
                latency = response_data.get("latency_ms", 0.0)
                buffer_fill = response_data.get("buffer_fill_pct", 0.0)
                
                print(
                    f"\rTick {count+1:4d} | Mid: ${mid_price:,.2f} | "
                    f"Pred: {direction:<5} (conf={confidence:.2%}) | "
                    f"Fill: {buffer_fill:.1f}% | Latency: {latency:.1f}ms",
                    end="",
                    flush=True
                )
            except urllib.error.URLError as e:
                print(f"\n[ERROR] Connection failed: {e.reason}. Is FastAPI server running on port 8000?")
                time.sleep(2.0)
            except Exception as e:
                print(f"\n[ERROR] Request failed: {e}")
                time.sleep(2.0)

            count += 1
            if args.limit > 0 and count >= args.limit:
                break
            time.sleep(args.interval)

    except KeyboardInterrupt:
        print("\nStreaming stopped by user.")
    
    print(f"\nFinished streaming {count} ticks.")


if __name__ == "__main__":
    main()
