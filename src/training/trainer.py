"""
Training Loop with TensorBoard Logging
=========================================
Generic trainer supporting both DeepLOB and LOB-Transformer models.

Features:
  - AdamW optimiser with cosine annealing LR schedule
  - Gradient clipping (critical for noisy financial data)
  - TensorBoard logging: losses, accuracy, F1, confusion matrix
  - Early stopping with patience
  - Checkpoint saving (best validation F1)
"""

import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from training.evaluate import Evaluator

logger = logging.getLogger(__name__)


class Trainer:
    """Generic training loop for LOB prediction models."""

    def __init__(
        self,
        model: nn.Module,
        loss_fn: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device,
        config: dict,
    ):
        """
        Args:
            model: The model to train.
            loss_fn: Loss function (CombinedLoss or ClassificationOnlyLoss).
            train_loader: Training DataLoader.
            val_loader: Validation DataLoader.
            device: torch device.
            config: Training configuration dictionary.
        """
        self.model = model.to(device)
        self.loss_fn = loss_fn.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.config = config

        # Optimiser
        self.optimizer = AdamW(
            model.parameters(),
            lr=config.get("learning_rate", 1e-4),
            weight_decay=config.get("weight_decay", 1e-5),
        )

        # Scheduler
        max_epochs = config.get("max_epochs", 100)
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=max_epochs,
            eta_min=config.get("learning_rate", 1e-4) * 0.01,
        )

        # Training params
        self.max_epochs = max_epochs
        self.patience = config.get("early_stopping_patience", 10)
        self.grad_clip = config.get("gradient_clip_max_norm", 1.0)
        self.log_every = config.get("log_every_n_steps", 50)
        self.is_multi_task = config.get("multi_task", True)

        # TensorBoard
        log_dir = Path(config.get("log_dir", "runs"))
        experiment_name = config.get("experiment_name", "default")
        self.writer = SummaryWriter(log_dir / experiment_name)

        # Checkpointing
        self.checkpoint_dir = Path(config.get("checkpoint_dir", "checkpoints"))
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Evaluator
        self.evaluator = Evaluator(num_classes=config.get("num_classes", 3))

        # State
        self.best_val_f1 = 0.0
        self.epochs_without_improvement = 0
        self.global_step = 0

    def train(self) -> dict:
        """Run full training loop. Returns best metrics."""
        logger.info(
            f"Starting training: {self.max_epochs} epochs, "
            f"patience={self.patience}, device={self.device}"
        )
        logger.info(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")

        best_metrics = {}

        for epoch in range(1, self.max_epochs + 1):
            # Train one epoch
            train_metrics = self._train_epoch(epoch)

            # Validate
            val_metrics = self._validate(epoch)

            # Log epoch metrics
            self._log_epoch(epoch, train_metrics, val_metrics)

            # Update scheduler
            self.scheduler.step()

            # Check for improvement
            current_f1 = val_metrics.get("f1_macro", 0)
            if current_f1 > self.best_val_f1:
                self.best_val_f1 = current_f1
                self.epochs_without_improvement = 0
                best_metrics = val_metrics.copy()
                best_metrics["epoch"] = epoch
                self._save_checkpoint(epoch, val_metrics)
                logger.info(f"  ✓ New best F1: {current_f1:.4f}")
            else:
                self.epochs_without_improvement += 1

            # Early stopping
            if self.epochs_without_improvement >= self.patience:
                logger.info(
                    f"Early stopping at epoch {epoch} "
                    f"(no improvement for {self.patience} epochs)"
                )
                break

        self.writer.close()
        logger.info(f"Training complete. Best val F1: {self.best_val_f1:.4f}")
        return best_metrics

    def _train_epoch(self, epoch: int) -> dict:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        all_preds = []
        all_targets = []
        num_batches = 0

        for batch_idx, (x, y_class, y_return) in enumerate(self.train_loader):
            x = x.to(self.device)
            y_class = y_class.to(self.device)
            y_return = y_return.to(self.device)

            self.optimizer.zero_grad()

            # Forward pass
            if self.is_multi_task:
                output = self._forward_multi_task(x)
                class_logits = output["class_logits"]
                return_pred = output["return_pred"]
                loss, loss_dict = self.loss_fn(
                    class_logits, y_class, return_pred, y_return
                )
            else:
                output = self._forward_single_task(x)
                class_logits = output["class_logits"]
                loss, loss_dict = self.loss_fn(class_logits, y_class)

            # Backward pass
            loss.backward()

            # Gradient clipping
            if self.grad_clip > 0:
                nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.grad_clip
                )

            self.optimizer.step()

            # Track metrics
            total_loss += loss.item()
            preds = class_logits.argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(y_class.cpu().numpy())
            num_batches += 1
            self.global_step += 1

            # Step-level logging
            if self.global_step % self.log_every == 0:
                self.writer.add_scalar(
                    "train/step_loss", loss.item(), self.global_step
                )
                for key, val in loss_dict.items():
                    self.writer.add_scalar(
                        f"train/step_{key}", val, self.global_step
                    )
                self.writer.add_scalar(
                    "train/lr", self.optimizer.param_groups[0]["lr"],
                    self.global_step,
                )

        # Compute epoch metrics
        avg_loss = total_loss / max(num_batches, 1)
        metrics = self.evaluator.compute(
            np.array(all_targets), np.array(all_preds)
        )
        metrics["loss"] = avg_loss

        return metrics

    @torch.no_grad()
    def _validate(self, epoch: int) -> dict:
        """Validate on the validation set."""
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_targets = []
        num_batches = 0

        for x, y_class, y_return in self.val_loader:
            x = x.to(self.device)
            y_class = y_class.to(self.device)
            y_return = y_return.to(self.device)

            if self.is_multi_task:
                output = self._forward_multi_task(x)
                class_logits = output["class_logits"]
                return_pred = output["return_pred"]
                loss, _ = self.loss_fn(
                    class_logits, y_class, return_pred, y_return
                )
            else:
                output = self._forward_single_task(x)
                class_logits = output["class_logits"]
                loss, _ = self.loss_fn(class_logits, y_class)

            total_loss += loss.item()
            preds = class_logits.argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(y_class.cpu().numpy())
            num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)
        metrics = self.evaluator.compute(
            np.array(all_targets), np.array(all_preds)
        )
        metrics["loss"] = avg_loss

        return metrics

    def _forward_multi_task(self, x: torch.Tensor) -> dict:
        """Forward pass handling both LOB-Transformer and DeepLOB-MT."""
        if hasattr(self.model, "forward") and "return_attention" in self.model.forward.__code__.co_varnames:
            # LOB-Transformer
            return self.model(x)
        else:
            # DeepLOB-MT returns (class_logits, return_pred)
            class_logits, return_pred = self.model(x)
            return {"class_logits": class_logits, "return_pred": return_pred}

    def _forward_single_task(self, x: torch.Tensor) -> dict:
        """Forward pass for single-task (classification only)."""
        if hasattr(self.model, "forward") and "return_attention" in self.model.forward.__code__.co_varnames:
            output = self.model(x)
            return {"class_logits": output["class_logits"]}
        else:
            class_logits, _ = self.model(x)
            return {"class_logits": class_logits}

    def _log_epoch(self, epoch: int, train_metrics: dict, val_metrics: dict):
        """Log epoch-level metrics to TensorBoard and console."""
        # TensorBoard (only log scalar values)
        for key, val in train_metrics.items():
            if isinstance(val, (int, float)):
                self.writer.add_scalar(f"train/{key}", val, epoch)
        for key, val in val_metrics.items():
            if isinstance(val, (int, float)):
                self.writer.add_scalar(f"val/{key}", val, epoch)

        # Console
        logger.info(
            f"Epoch {epoch:3d} | "
            f"Train Loss: {train_metrics['loss']:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"Val F1: {val_metrics.get('f1_macro', 0):.4f} | "
            f"Val Acc: {val_metrics.get('accuracy', 0):.4f} | "
            f"LR: {self.optimizer.param_groups[0]['lr']:.2e}"
        )

    def _save_checkpoint(self, epoch: int, metrics: dict):
        """Save model checkpoint."""
        experiment_name = self.config.get("experiment_name", "default")
        filepath = self.checkpoint_dir / f"{experiment_name}_best.pt"

        torch.save({
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "metrics": metrics,
            "config": self.config,
        }, filepath)

        logger.info(f"Saved checkpoint to {filepath}")
