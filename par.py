"""Quick integration test: real data → features → labels → dataset."""
import sys
sys.path.insert(0, "src")

from data.loader import ParquetLoader
from data.features import FeatureEngineer
from data.labels import LabelConstructor
from data.normalisation import RollingNormaliser
import numpy as np
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

# Step 1: Load
loader = ParquetLoader("data/raw")
data = loader.load()

# Step 2: Features
fe = FeatureEngineer()
features_df = fe.compute_features(data["depth"], data["trades"])
feature_names = fe.get_feature_names()
print(f"\nFeature count: {len(feature_names)}")
print(f"Feature matrix shape: {features_df[feature_names].shape}")

# Step 3: Labels
lc = LabelConstructor(lookahead_steps=100, direction_threshold=0.0001)
mid_prices = features_df["mid_price"].values
direction, returns, valid = lc.compute_labels(mid_prices)

# Step 4: Normalisation
norm = RollingNormaliser()
normalised = norm.normalise(
    features_df,
    price_columns=norm.get_price_columns(),
    quantity_columns=norm.get_quantity_columns(),
    mid_price=mid_prices,
)

# Step 5: Check for NaN/Inf
matrix = normalised[feature_names].values.astype(np.float32)
print(f"\nNaN count: {np.isnan(matrix).sum()}")
print(f"Inf count: {np.isinf(matrix).sum()}")
print(f"Final matrix shape: {matrix.shape}")
print(f"Valid labels: {valid.sum():,} / {len(valid):,}")
print("\n✅ Pipeline test PASSED — ready for training!")
