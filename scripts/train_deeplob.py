"""
Training Script — DeepLOB / DeepLOB-MT
=========================================
Entry point for training the DeepLOB baseline and its multi-task extension.

Usage:
    python scripts/train_deeplob.py                  # Default: DeepLOB-MT with synthetic data
    python scripts/train_deeplob.py --single-task     # Classification only
    python scripts/train_deeplob.py --data-dir data/raw/depth/date=2024-01-15
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from data.synthetic import SyntheticLOBGenerator
from data.loader import ParquetLoader
from data.features import FeatureEngineer
from data.labels import LabelConstructor
from data.normalisation import RollingNormaliser
from data.dataset import create_temporal_splits, build_dataloaders
from models.deeplob import DeepLOB
from models.deeplob_mt import DeepLOBMultiTask
from models.losses import CombinedLoss, ClassificationOnlyLoss
from training.trainer import Trainer


def main(args):
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logger = logging.getLogger(__name__)

    # Load config
    config_path = Path(__file__).resolve().parent.parent / "config" / "config.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Set seed
    seed = config["project"]["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Device
    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        logger.info("Using CPU")

    # ===== Data =====
    logger.info("=" * 60)
    logger.info("STEP 1: Loading data")
    logger.info("=" * 60)

    if args.use_real_data:
        logger.info("Loading real Binance data from Parquet files...")
        loader = ParquetLoader(raw_dir=config["data"]["raw_dir"])
        data = loader.load()
    else:
        logger.info("Generating synthetic LOB data...")
        generator = SyntheticLOBGenerator(
            num_snapshots=args.num_snapshots,
            seed=seed,
        )
        data = generator.generate()

    depth_df = data["depth"]
    trades_df = data["trades"]

    # ===== Feature Engineering =====
    logger.info("=" * 60)
    logger.info("STEP 2: Computing features")
    logger.info("=" * 60)

    feature_eng = FeatureEngineer(
        depth_levels=config["data"]["depth_levels"],
        obi_depths=config["features"]["obi_depths"],
    )
    features_df = feature_eng.compute_features(depth_df, trades_df)

    # For DeepLOB: use only the 40 raw LOB features (matching the paper)
    raw_cols = []
    for i in range(1, 21):
        raw_cols.extend([
            f"raw_bid_price_{i}", f"raw_ask_price_{i}",
            f"raw_bid_qty_{i}", f"raw_ask_qty_{i}",
        ])

    # Select features based on mode
    if args.use_engineered:
        feature_names = feature_eng.get_feature_names()
        logger.info(f"Using all {len(feature_names)} engineered features")
    else:
        feature_names = raw_cols[:40]
        logger.info(f"Using {len(feature_names)} raw LOB features (paper mode)")

    # ===== Labels =====
    logger.info("=" * 60)
    logger.info("STEP 3: Computing labels")
    logger.info("=" * 60)

    label_constructor = LabelConstructor(
        lookahead_steps=config["labels"]["lookahead_steps"],
        direction_threshold=config["labels"]["direction_threshold"],
    )
    mid_prices = features_df["mid_price"].values
    direction_labels, return_labels, valid_mask = label_constructor.compute_labels(mid_prices)
    class_weights = label_constructor.compute_class_weights(direction_labels, valid_mask)

    # ===== Normalisation =====
    logger.info("=" * 60)
    logger.info("STEP 4: Normalising features")
    logger.info("=" * 60)

    normaliser = RollingNormaliser(
        rolling_window_steps=config["features"]["normalisation"]["rolling_window_s"]
        * (1000 // config["data"]["snapshot_interval_ms"]),
    )
    normalised_df = normaliser.normalise(
        features_df,
        price_columns=normaliser.get_price_columns(),
        quantity_columns=normaliser.get_quantity_columns(),
        mid_price=mid_prices,
    )

    # Extract feature matrix
    feature_matrix = normalised_df[feature_names].values.astype(np.float32)
    logger.info(f"Feature matrix shape: {feature_matrix.shape}")

    # ===== Dataset =====
    logger.info("=" * 60)
    logger.info("STEP 5: Creating datasets and dataloaders")
    logger.info("=" * 60)

    seq_len = config["features"]["sequence_length"]
    train_ds, val_ds, test_ds = create_temporal_splits(
        features=feature_matrix,
        direction_labels=direction_labels,
        return_labels=return_labels.astype(np.float32),
        valid_mask=valid_mask,
        sequence_length=seq_len,
    )

    batch_size = config["training"]["batch_size"]
    train_loader, val_loader, test_loader = build_dataloaders(
        train_ds, val_ds, test_ds,
        batch_size=batch_size,
        num_workers=0,  # Windows compatibility
        pin_memory=torch.cuda.is_available(),
    )

    # ===== Model =====
    logger.info("=" * 60)
    logger.info("STEP 6: Building model")
    logger.info("=" * 60)

    input_features = len(feature_names)
    is_multi_task = not args.single_task

    if is_multi_task:
        model = DeepLOBMultiTask(
            input_features=input_features,
            sequence_length=seq_len,
            **config["deeplob"],
        )
        loss_fn = CombinedLoss(
            alpha=config["training"]["loss_alpha"],
            class_weights=torch.tensor(class_weights, dtype=torch.float32),
        )
        experiment_name = "deeplob_mt"
    else:
        model = DeepLOB(
            input_features=input_features,
            sequence_length=seq_len,
            **config["deeplob"],
        )
        loss_fn = ClassificationOnlyLoss(
            class_weights=torch.tensor(class_weights, dtype=torch.float32),
        )
        experiment_name = "deeplob_base"

    if args.use_engineered:
        experiment_name += "_engineered"

    logger.info(f"Model: {experiment_name}")
    logger.info(f"Parameters: {model.count_parameters():,}")

    # ===== Training =====
    logger.info("=" * 60)
    logger.info("STEP 7: Training")
    logger.info("=" * 60)

    train_config = {
        **config["training"],
        "experiment_name": experiment_name,
        "multi_task": is_multi_task,
        "num_classes": config["labels"]["num_classes"],
    }

    trainer = Trainer(
        model=model,
        loss_fn=loss_fn,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        config=train_config,
    )

    best_metrics = trainer.train()

    logger.info("=" * 60)
    logger.info("Training complete!")
    logger.info(f"Best validation metrics: {best_metrics}")
    logger.info("=" * 60)

    return best_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DeepLOB baseline")
    parser.add_argument(
        "--single-task", action="store_true",
        help="Classification only (no regression head)",
    )
    parser.add_argument(
        "--use-engineered", action="store_true",
        help="Use all engineered features (vs raw LOB only)",
    )
    parser.add_argument(
        "--num-snapshots", type=int, default=100_000,
        help="Number of synthetic snapshots to generate",
    )
    parser.add_argument(
        "--use-real-data", action="store_true",
        help="Use real Binance Parquet data instead of synthetic",
    )
    args = parser.parse_args()
    main(args)
