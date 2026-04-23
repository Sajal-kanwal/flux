"""
Training Script — LOB-Transformer
====================================
Entry point for training the main LOB-Transformer model.

Usage:
    python scripts/train_transformer.py                     # Full model
    python scripts/train_transformer.py --no-vsn            # Without VSN (ablation)
    python scripts/train_transformer.py --n-heads 8         # 8 attention heads
    python scripts/train_transformer.py --seq-len 200       # Longer context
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
from models.lob_transformer import LOBTransformer
from models.losses import CombinedLoss
from training.trainer import Trainer


def main(args):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logger = logging.getLogger(__name__)

    # Load config
    config_path = Path(__file__).resolve().parent.parent / "config" / "config.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)

    seed = config["project"]["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # ===== Data Pipeline =====
    if args.use_real_data:
        logger.info("Loading real Binance data from Parquet files...")
        loader = ParquetLoader(raw_dir=config["data"]["raw_dir"])
        data = loader.load()
    else:
        logger.info("Generating synthetic data...")
        generator = SyntheticLOBGenerator(num_snapshots=args.num_snapshots, seed=seed)
        data = generator.generate()

    logger.info("Computing features...")
    feature_eng = FeatureEngineer()
    features_df = feature_eng.compute_features(data["depth"], data["trades"])
    feature_names = feature_eng.get_feature_names()

    logger.info("Computing labels...")
    label_constructor = LabelConstructor(
        lookahead_steps=config["labels"]["lookahead_steps"],
        direction_threshold=config["labels"]["direction_threshold"],
    )
    mid_prices = features_df["mid_price"].values
    direction_labels, return_labels, valid_mask = label_constructor.compute_labels(mid_prices)
    class_weights = label_constructor.compute_class_weights(direction_labels, valid_mask)

    logger.info("Normalising...")
    normaliser = RollingNormaliser()
    normalised_df = normaliser.normalise(
        features_df,
        price_columns=normaliser.get_price_columns(),
        quantity_columns=normaliser.get_quantity_columns(),
        mid_price=mid_prices,
    )

    feature_matrix = normalised_df[feature_names].values.astype(np.float32)
    input_dim = feature_matrix.shape[1]

    # Override sequence length if specified
    seq_len = args.seq_len or config["features"]["sequence_length"]

    logger.info("Creating datasets...")
    train_ds, val_ds, test_ds = create_temporal_splits(
        features=feature_matrix,
        direction_labels=direction_labels,
        return_labels=return_labels.astype(np.float32),
        valid_mask=valid_mask,
        sequence_length=seq_len,
    )

    train_loader, val_loader, test_loader = build_dataloaders(
        train_ds, val_ds, test_ds,
        batch_size=config["training"]["batch_size"],
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    # ===== Model =====
    n_heads = args.n_heads or config["transformer"]["n_heads"]
    use_vsn = not args.no_vsn

    model = LOBTransformer(
        input_dim=input_dim,
        d_model=config["transformer"]["d_model"],
        n_heads=n_heads,
        lstm_hidden=config["transformer"]["lstm_hidden"],
        lstm_layers=config["transformer"]["lstm_layers"],
        num_classes=config["labels"]["num_classes"],
        dropout=config["transformer"]["dropout"],
        use_vsn=use_vsn,
    )

    experiment_name = "lob_transformer"
    if not use_vsn:
        experiment_name += "_no_vsn"
    if n_heads != 4:
        experiment_name += f"_heads{n_heads}"
    if seq_len != 100:
        experiment_name += f"_seq{seq_len}"

    logger.info(f"Model: {experiment_name}")
    logger.info(f"Parameters: {model.count_parameters():,}")
    logger.info(f"Input dim: {input_dim}, d_model: {config['transformer']['d_model']}")
    logger.info(f"Heads: {n_heads}, VSN: {use_vsn}, Seq len: {seq_len}")

    loss_fn = CombinedLoss(
        alpha=config["training"]["loss_alpha"],
        class_weights=torch.tensor(class_weights, dtype=torch.float32),
    )

    # ===== Training =====
    train_config = {
        **config["training"],
        "experiment_name": experiment_name,
        "multi_task": True,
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

    logger.info(f"Training complete! Best metrics: {best_metrics}")
    return best_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train LOB-Transformer")
    parser.add_argument("--no-vsn", action="store_true", help="Disable Variable Selection Network")
    parser.add_argument("--n-heads", type=int, help="Number of attention heads")
    parser.add_argument("--seq-len", type=int, help="Sequence length (timesteps)")
    parser.add_argument("--num-snapshots", type=int, default=100_000, help="Synthetic data size")
    parser.add_argument("--use-real-data", action="store_true", help="Use real Binance Parquet data instead of synthetic")
    args = parser.parse_args()
    main(args)
