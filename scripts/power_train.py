"""
Power Training Script — State-of-the-Art LOB-Transformer
===========================================================
Trains the LOB-Transformer with every modern optimization technique
to achieve maximum accuracy in minimum wall-clock time.

Techniques Applied:
  1. Automatic Mixed Precision (AMP/FP16) — ~2x GPU speedup
  2. Gradient Accumulation — simulates batch_size=1024 without OOM
  3. Linear Warmup + Cosine Annealing — optimal LR schedule
  4. Label Smoothing — prevents overconfidence, better generalization
  5. Stochastic Weight Averaging (SWA) — ensembles last N epochs for free
  6. Feature Noise Augmentation — dropout on input features during train
  7. Focal Loss weighting — hard example mining for imbalanced classes
  8. torch.compile — kernel fusion for extra ~15% speed
  9. Multi-regime 600k synthetic dataset with calibrated IC signal

Usage:
    python scripts/power_train.py
    python scripts/power_train.py --snapshots 300000   # Faster, less data
    python scripts/power_train.py --epochs 50          # More epochs
    python scripts/power_train.py --no-compile         # Skip torch.compile

Output:
    checkpoints/power_model_best.pt    — Best F1 checkpoint
    checkpoints/power_model_swa.pt     — SWA-averaged model (usually better)
    results/power_train_results.json   — Full metrics
"""

import argparse
import json
import logging
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.swa_utils import AveragedModel, SWALR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from data.synthetic import SyntheticLOBGenerator
from data.features import FeatureEngineer
from data.labels import LabelConstructor
from data.normalisation import RollingNormaliser
from data.dataset import create_temporal_splits, build_dataloaders
from models.lob_transformer import LOBTransformer
from training.evaluate import Evaluator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Focal Loss (handles class imbalance far better than weighted CE)
# ─────────────────────────────────────────────────────────────────────────────
class FocalLoss(nn.Module):
    """
    Focal Loss: down-weights easy examples, focuses on hard ones.
    Especially effective for imbalanced LOB data (rare UP/DOWN vs majority FLAT).

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    gamma=2 is standard. Higher gamma = more focus on hard examples.
    """
    def __init__(self, class_weights: torch.Tensor, gamma: float = 2.0,
                 label_smoothing: float = 0.05):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("class_weights", class_weights)
        self.label_smoothing = label_smoothing
        self.num_classes = len(class_weights)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Label smoothing: soften hard one-hot targets
        with torch.no_grad():
            smooth_targets = torch.zeros_like(logits)
            smooth_targets.fill_(self.label_smoothing / (self.num_classes - 1))
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing)

        log_probs = torch.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)

        # Focal weight: (1 - p_t)^gamma
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        focal_weight = (1.0 - pt) ** self.gamma

        # Class weight from buffer
        weight = self.class_weights[targets]

        # Cross-entropy with smooth targets
        ce_loss = -(smooth_targets * log_probs).sum(dim=-1)

        # Apply focal weight + class weight
        loss = focal_weight * weight * ce_loss
        return loss.mean()


class PowerLoss(nn.Module):
    """Combined Focal Classification + Huber Regression loss."""
    def __init__(self, class_weights: torch.Tensor, alpha: float = 0.7,
                 gamma: float = 2.0, label_smoothing: float = 0.05):
        super().__init__()
        self.alpha = alpha
        self.focal = FocalLoss(class_weights, gamma, label_smoothing)
        self.huber = nn.HuberLoss(delta=0.01)

    def forward(self, class_logits, targets, return_pred, return_targets):
        cls_loss = self.focal(class_logits, targets)
        reg_loss = self.huber(return_pred.squeeze(-1), return_targets)
        total = self.alpha * cls_loss + (1 - self.alpha) * reg_loss
        return total, {"cls_loss": cls_loss.item(), "reg_loss": reg_loss.item()}


# ─────────────────────────────────────────────────────────────────────────────
# Feature augmentation: random Gaussian noise on input during training
# ─────────────────────────────────────────────────────────────────────────────
class AugmentedDataLoader:
    """Wraps a DataLoader and adds random feature noise during training."""
    def __init__(self, loader: DataLoader, noise_std: float = 0.01):
        self.loader = loader
        self.noise_std = noise_std

    def __iter__(self):
        for x, y_class, y_return in self.loader:
            if self.noise_std > 0:
                x = x + torch.randn_like(x) * self.noise_std
            yield x, y_class, y_return

    def __len__(self):
        return len(self.loader)


# ─────────────────────────────────────────────────────────────────────────────
# Warmup + Cosine LR schedule
# ─────────────────────────────────────────────────────────────────────────────
def get_cosine_schedule_with_warmup(optimizer, warmup_steps: int, total_steps: int,
                                     min_lr_ratio: float = 0.05):
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(
            max(1, total_steps - warmup_steps)
        )
        return max(min_lr_ratio, 0.5 * (1.0 + math.cos(math.pi * progress)))

    from torch.optim.lr_scheduler import LambdaLR
    return LambdaLR(optimizer, lr_lambda)


# ─────────────────────────────────────────────────────────────────────────────
# Data preparation
# ─────────────────────────────────────────────────────────────────────────────
def prepare_data(num_snapshots: int, seed: int):
    logger.info(f"Generating {num_snapshots:,} multi-regime synthetic snapshots...")
    gen = SyntheticLOBGenerator(
        num_snapshots=num_snapshots,
        seed=seed,
        signal_ic=0.20,          # Slightly stronger signal than default 0.15
    )
    data = gen.generate()

    depth_df = data["depth"]
    trades_df = data["trades"]

    logger.info("Computing 92 engineered features...")
    fe = FeatureEngineer(depth_levels=20, obi_depths=[1, 5, 10, 20])
    features_df = fe.compute_features(depth_df, trades_df)
    feature_names = fe.get_feature_names()

    logger.info("Computing labels (k=100 lookahead)...")
    lc = LabelConstructor(lookahead_steps=100, direction_threshold=0.0001)
    mid_prices = features_df["mid_price"].values
    direction_labels, return_labels, valid_mask = lc.compute_labels(mid_prices)
    class_weights = lc.compute_class_weights(direction_labels, valid_mask)

    logger.info("Normalising features...")
    norm = RollingNormaliser()
    norm_df = norm.normalise(
        features_df,
        price_columns=norm.get_price_columns(),
        quantity_columns=norm.get_quantity_columns(),
        mid_price=mid_prices,
    )

    feature_matrix = norm_df[feature_names].values.astype(np.float32)

    dist = {
        "DOWN": int((direction_labels == 0).sum()),
        "FLAT": int((direction_labels == 1).sum()),
        "UP":   int((direction_labels == 2).sum()),
    }
    logger.info(f"Label distribution: {dist}")
    logger.info(f"Class weights: {class_weights.round(3)}")

    return feature_matrix, direction_labels, return_labels.astype(np.float32), \
           valid_mask, class_weights, feature_names


# ─────────────────────────────────────────────────────────────────────────────
# Training loop with AMP + gradient accumulation
# ─────────────────────────────────────────────────────────────────────────────
def train_epoch(model, loader, loss_fn, optimizer, scaler, device,
                accum_steps: int, grad_clip: float, epoch: int,
                writer: SummaryWriter, global_step: int):
    model.train()
    total_loss = 0.0
    all_preds, all_targets = [], []
    optimizer.zero_grad()

    for batch_idx, (x, y_class, y_return) in enumerate(loader):
        x        = x.to(device, non_blocking=True)
        y_class  = y_class.to(device, non_blocking=True)
        y_return = y_return.to(device, non_blocking=True)

        # AMP forward pass (FP16 on CUDA, FP32 fallback on CPU)
        with autocast(device_type=device.type, enabled=(device.type == "cuda")):
            output = model(x)
            class_logits = output["class_logits"]
            return_pred  = output.get("return_pred", torch.zeros_like(y_return))
            loss, loss_dict = loss_fn(class_logits, y_class, return_pred, y_return)
            loss = loss / accum_steps   # Scale for gradient accumulation

        # AMP backward
        scaler.scale(loss).backward()

        # Gradient accumulation: only step every `accum_steps` batches
        if (batch_idx + 1) % accum_steps == 0 or (batch_idx + 1) == len(loader):
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            global_step += 1

            if global_step % 100 == 0:
                writer.add_scalar("train/loss", loss.item() * accum_steps, global_step)
                writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], global_step)

        total_loss += loss.item() * accum_steps
        preds = class_logits.argmax(dim=-1).cpu().numpy()
        all_preds.extend(preds)
        all_targets.extend(y_class.cpu().numpy())

    return total_loss / len(loader), np.array(all_targets), np.array(all_preds), global_step


@torch.no_grad()
def validate(model, loader, loss_fn, device):
    model.eval()
    total_loss = 0.0
    all_preds, all_targets = [], []

    for x, y_class, y_return in loader:
        x        = x.to(device, non_blocking=True)
        y_class  = y_class.to(device, non_blocking=True)
        y_return = y_return.to(device, non_blocking=True)

        with autocast(device_type=device.type, enabled=(device.type == "cuda")):
            output = model(x)
            class_logits = output["class_logits"]
            return_pred  = output.get("return_pred", torch.zeros_like(y_return))
            loss, _ = loss_fn(class_logits, y_class, return_pred, y_return)

        total_loss += loss.item()
        all_preds.extend(class_logits.argmax(dim=-1).cpu().numpy())
        all_targets.extend(y_class.cpu().numpy())

    return total_loss / len(loader), np.array(all_targets), np.array(all_preds)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Power training — state-of-the-art LOB-Transformer")
    parser.add_argument("--snapshots",   type=int, default=500_000, help="Synthetic dataset size")
    parser.add_argument("--epochs",      type=int, default=60,      help="Max training epochs")
    parser.add_argument("--batch-size",  type=int, default=256,     help="Per-GPU batch size")
    parser.add_argument("--accum-steps", type=int, default=4,       help="Gradient accumulation steps (effective_bs = batch*accum)")
    parser.add_argument("--lr",          type=float, default=3e-4,  help="Peak learning rate")
    parser.add_argument("--d-model",     type=int, default=128,     help="Transformer hidden dim (128=large, 64=default)")
    parser.add_argument("--n-heads",     type=int, default=8,       help="Attention heads")
    parser.add_argument("--swa-start",   type=int, default=40,      help="Epoch to start SWA")
    parser.add_argument("--no-compile",  action="store_true",       help="Disable torch.compile")
    parser.add_argument("--seed",        type=int, default=42)
    args = parser.parse_args()

    # ── Device setup ──────────────────────────────────────────────────────────
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = device.type == "cuda"

    if is_cuda:
        cudnn.benchmark       = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32       = True
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        logger.info(f"GPU: {torch.cuda.get_device_name(0)} ({vram:.1f}GB) | TF32 + cuDNN.benchmark ON")
    else:
        logger.info("Running on CPU — training will be slow")

    eff_batch = args.batch_size * args.accum_steps
    logger.info(f"Effective batch size: {eff_batch} ({args.batch_size} × {args.accum_steps} accum steps)")

    # ── Data ──────────────────────────────────────────────────────────────────
    feature_matrix, direction_labels, return_labels, valid_mask, \
        class_weights, feature_names = prepare_data(args.snapshots, args.seed)

    input_dim = feature_matrix.shape[1]
    logger.info(f"Input features: {input_dim}")

    train_ds, val_ds, test_ds = create_temporal_splits(
        features=feature_matrix,
        direction_labels=direction_labels,
        return_labels=return_labels,
        valid_mask=valid_mask,
        sequence_length=100,
    )

    nw = 4 if is_cuda else 0
    train_loader_raw, val_loader, test_loader = build_dataloaders(
        train_ds, val_ds, test_ds,
        batch_size=args.batch_size,
        num_workers=nw,
        pin_memory=is_cuda,
        persistent_workers=is_cuda and nw > 0,
        prefetch_factor=2 if (is_cuda and nw > 0) else None,
    )
    # Wrap training loader with feature augmentation
    train_loader = AugmentedDataLoader(train_loader_raw, noise_std=0.005)

    logger.info(f"Train: {len(train_ds):,} | Val: {len(val_ds):,} | Test: {len(test_ds):,}")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = LOBTransformer(
        input_dim=input_dim,
        d_model=args.d_model,
        n_heads=args.n_heads,
        lstm_hidden=args.d_model,
        lstm_layers=2,
        num_classes=3,
        dropout=0.15,
        use_vsn=True,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {n_params:,} | d_model={args.d_model} | heads={args.n_heads}")

    # torch.compile for kernel fusion (~15% speedup, 30-60s compile overhead)
    if not args.no_compile and hasattr(torch, "compile"):
        logger.info("Compiling model with torch.compile(mode='reduce-overhead')...")
        model = torch.compile(model, mode="reduce-overhead")

    # ── Loss, Optimizer, Scheduler ────────────────────────────────────────────
    cw_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)
    loss_fn = PowerLoss(cw_tensor, alpha=0.7, gamma=2.0, label_smoothing=0.05).to(device)

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4,
                      betas=(0.9, 0.98), eps=1e-8)   # Transformer-tuned betas

    total_steps = len(train_loader) * args.epochs // args.accum_steps
    warmup_steps = total_steps // 10     # 10% warmup
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    # AMP GradScaler (no-op on CPU)
    scaler = GradScaler(enabled=is_cuda)

    # Stochastic Weight Averaging
    swa_model = AveragedModel(model)
    swa_scheduler = SWALR(optimizer, swa_lr=args.lr * 0.05, anneal_epochs=5)
    swa_started = False

    # ── Training loop ─────────────────────────────────────────────────────────
    writer = SummaryWriter(f"runs/power_model")
    evaluator = Evaluator(num_classes=3)
    checkpoint_dir = Path("checkpoints")
    checkpoint_dir.mkdir(exist_ok=True)

    best_f1 = 0.0
    best_metrics = {}
    global_step = 0
    patience = 15
    no_improve = 0

    logger.info("=" * 65)
    logger.info("POWER TRAINING START")
    logger.info(f"  Epochs:        {args.epochs}")
    logger.info(f"  Effective BS:  {eff_batch}")
    logger.info(f"  Peak LR:       {args.lr}")
    logger.info(f"  Warmup steps:  {warmup_steps}")
    logger.info(f"  SWA from:      epoch {args.swa_start}")
    logger.info(f"  Focal gamma:   2.0 | Label smoothing: 0.05")
    logger.info("=" * 65)

    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        # ── Train ──
        train_loss, train_tgt, train_pred, global_step = train_epoch(
            model, train_loader, loss_fn, optimizer, scaler, device,
            args.accum_steps, grad_clip=1.0,
            epoch=epoch, writer=writer, global_step=global_step,
        )

        # ── LR step (before SWA kicks in) ──
        if epoch < args.swa_start:
            scheduler.step()
        else:
            # SWA phase: update the running average model
            if not swa_started:
                logger.info(f"  >> SWA phase started at epoch {epoch}")
                swa_started = True
            swa_model.update_parameters(model)
            swa_scheduler.step()

        # ── Validate ──
        val_loss, val_tgt, val_pred = validate(model, val_loader, loss_fn, device)

        train_m = evaluator.compute(train_tgt, train_pred)
        val_m   = evaluator.compute(val_tgt, val_pred)

        writer.add_scalars("loss",     {"train": train_loss, "val": val_loss}, epoch)
        writer.add_scalars("f1_macro", {"train": train_m["f1_macro"], "val": val_m["f1_macro"]}, epoch)
        writer.add_scalars("accuracy", {"train": train_m["accuracy"], "val": val_m["accuracy"]}, epoch)

        elapsed = time.time() - t_start
        logger.info(
            f"Epoch {epoch:3d}/{args.epochs} | "
            f"Loss {train_loss:.4f}→{val_loss:.4f} | "
            f"F1 {train_m['f1_macro']:.4f}→{val_m['f1_macro']:.4f} | "
            f"Acc {val_m['accuracy']:.4f} | "
            f"LR {optimizer.param_groups[0]['lr']:.2e} | "
            f"{elapsed/60:.1f}m"
        )

        # ── Checkpoint ──
        val_f1 = val_m["f1_macro"]
        if val_f1 > best_f1:
            best_f1 = val_f1
            no_improve = 0
            best_metrics = {**val_m, "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss}
            torch.save({
                "epoch": epoch,
                "model_state_dict": (model._orig_mod.state_dict()
                                     if hasattr(model, "_orig_mod")
                                     else model.state_dict()),
                "metrics": best_metrics,
                "args": vars(args),
            }, checkpoint_dir / "power_model_best.pt")
            logger.info(f"  ✓ New best F1: {best_f1:.4f} — checkpoint saved")
        else:
            no_improve += 1
            if no_improve >= patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break

    # ── SWA final BN update ────────────────────────────────────────────────
    if swa_started:
        logger.info("Updating SWA BatchNorm statistics...")
        from torch.optim.swa_utils import update_bn
        # Build a simple loader for BN update
        bn_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                               num_workers=0)
        update_bn(
            ((x.to(device),) for x, *_ in bn_loader),
            swa_model,
        )

        # Evaluate SWA model
        logger.info("Evaluating SWA model on validation set...")
        val_loss_swa, swa_tgt, swa_pred = validate(swa_model, val_loader, loss_fn, device)
        swa_m = evaluator.compute(swa_tgt, swa_pred)
        logger.info(f"SWA Val F1: {swa_m['f1_macro']:.4f} | Acc: {swa_m['accuracy']:.4f}")

        torch.save({
            "model_state_dict": swa_model.module.state_dict(),
            "metrics": swa_m,
            "args": vars(args),
        }, checkpoint_dir / "power_model_swa.pt")
        logger.info("SWA model saved to checkpoints/power_model_swa.pt")

    # ── Final test evaluation ──────────────────────────────────────────────
    logger.info("Running final test set evaluation...")
    best_ckpt = torch.load(checkpoint_dir / "power_model_best.pt",
                            weights_only=False, map_location=device)
    # Load into a fresh model (not compiled) for clean evaluation
    eval_model = LOBTransformer(
        input_dim=input_dim, d_model=args.d_model, n_heads=args.n_heads,
        lstm_hidden=args.d_model, lstm_layers=2, num_classes=3,
        dropout=0.0, use_vsn=True,
    ).to(device)
    eval_model.load_state_dict(best_ckpt["model_state_dict"])

    test_loss, test_tgt, test_pred = validate(eval_model, test_loader, loss_fn, device)
    test_m = evaluator.compute(test_tgt, test_pred)

    total_time = (time.time() - t_start) / 60
    logger.info("=" * 65)
    logger.info("TRAINING COMPLETE")
    logger.info(f"  Total time     : {total_time:.1f} minutes")
    logger.info(f"  Best Val F1    : {best_f1:.4f}")
    logger.info(f"  Test F1        : {test_m['f1_macro']:.4f}")
    logger.info(f"  Test Accuracy  : {test_m['accuracy']:.4f}")
    logger.info(f"  Test MCC       : {test_m.get('mcc', 0):.4f}")
    logger.info("=" * 65)

    # ── Save results JSON ──────────────────────────────────────────────────
    Path("results").mkdir(exist_ok=True)
    results = {
        "best_val_f1": best_f1,
        "best_val_metrics": best_metrics,
        "test_metrics": test_m,
        "training_time_minutes": round(total_time, 1),
        "model_params": n_params,
        "config": vars(args),
    }
    with open("results/power_train_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info("Results saved to results/power_train_results.json")

    logger.info("\nNext step — start the inference server:")
    logger.info("  uvicorn src.api.main:app --host 0.0.0.0 --port 8000")


if __name__ == "__main__":
    main()
