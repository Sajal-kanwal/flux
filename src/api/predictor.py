"""
LOB-Transformer Inference Predictor
=====================================
Loads the best saved checkpoint and runs predictions on a
rolling 100-step buffer of LOB features.

Designed for use inside the FastAPI server — stateful, thread-safe.
"""
import logging
import threading
from pathlib import Path

import numpy as np
import torch

logger = logging.getLogger(__name__)

LABEL_MAP = {0: "DOWN", 1: "FLAT", 2: "UP"}


class LOBPredictor:
    """
    Stateful, thread-safe predictor with a rolling feature buffer.

    The predictor maintains a numpy buffer of shape (T, F) where:
        T = sequence_length (100 steps = 10 seconds at 100ms)
        F = number of features (93 engineered features)

    On each new tick, the oldest step is dropped, the new tick appended,
    and inference runs on the full buffer.
    """

    def __init__(
        self,
        checkpoint_path: str = "checkpoints/power_model_best.pt",
        sequence_length: int = 100,
        input_dim: int = 92,
        device: str = "auto",
    ):
        self.sequence_length = sequence_length
        self.input_dim = input_dim
        self._lock = threading.Lock()

        # Device
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        logger.info(f"Predictor using device: {self.device}")

        # Rolling buffer: zeros until filled
        self._buffer = np.zeros((sequence_length, input_dim), dtype=np.float32)
        self._buffer_ready = False
        self._ticks_received = 0

        # Load model
        self.checkpoint_path = checkpoint_path
        self._last_loaded_mtime = 0.0
        self.model = self._load_model(checkpoint_path)
        logger.info("Predictor initialized and ready.")

    def _load_model(self, checkpoint_path: str):
        """Load the best checkpoint from disk."""
        ckpt_path = Path(checkpoint_path)

        # Fallback chain: FLUX-TFT -> SWA -> Best Power -> Full Transformer -> DeepLOB
        fallbacks = [
            ("checkpoints/flux_tft_best.pt", 128),
            ("checkpoints/power_model_swa.pt", 92),
            ("checkpoints/power_model_best.pt", 92),
            ("checkpoints/transformer_full_best.pt", 92),
            ("checkpoints/deeplob_base_best.pt", 40),
        ]

        # If a specific checkpoint path is requested and exists, try that first
        # Compare using normalized Path objects to avoid Windows slash mismatch
        fallback_paths = [Path(f[0]).resolve() for f in fallbacks]
        if ckpt_path.exists() and ckpt_path.resolve() not in fallback_paths:
            fallbacks.insert(0, (str(ckpt_path), self.input_dim))

        model = None
        for path, dim in fallbacks:
            if Path(path).exists():
                try:
                    import sys
                    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

                    ckpt = torch.load(path, map_location="cpu", weights_only=False)
                    state_dict = ckpt.get("model_state_dict", ckpt)

                    is_flux_tft = any(
                        "quantile_head" in k or "dilated_conv" in k
                        for k in state_dict.keys()
                    )
                    is_transformer = any(
                        "vsn" in k or "attention" in k
                        for k in state_dict.keys()
                    )

                    d_model = 64
                    n_heads = 4
                    if isinstance(ckpt, dict) and "args" in ckpt:
                        saved_args = ckpt["args"]
                        d_model = saved_args.get("d_model", 64)
                        n_heads = saved_args.get("n_heads", 4)
                        logger.info(f"Detected model args in checkpoint: d_model={d_model}, n_heads={n_heads}")

                    if is_flux_tft:
                        from models.flux_tft import FluxTFT
                        model = FluxTFT(
                            input_dim=dim,
                            d_model=d_model,
                            n_heads=n_heads,
                            lstm_hidden=d_model,
                            lstm_layers=2,
                            num_classes=3,
                            dropout=0.0,
                            use_vsn=True,
                        )
                        self.input_dim = dim
                    elif is_transformer:
                        from models.lob_transformer import LOBTransformer
                        model = LOBTransformer(
                            input_dim=dim,
                            d_model=d_model,
                            n_heads=n_heads,
                            lstm_hidden=d_model,
                            lstm_layers=2,
                            num_classes=3,
                            dropout=0.0,
                            use_vsn=True,
                        )
                        self.input_dim = dim
                    else:
                        from models.deeplob_mt import DeepLOBMultiTask
                        model = DeepLOBMultiTask(
                            input_features=dim,
                            sequence_length=self.sequence_length,
                            dropout=0.0,
                        )
                        self.input_dim = dim

                    # Update buffer shape to match model input dimension
                    self._buffer = np.zeros((self.sequence_length, self.input_dim), dtype=np.float32)

                    model.load_state_dict(state_dict, strict=False)
                    model.eval()
                    model.to(self.device)
                    logger.info(f"Loaded checkpoint: {path} ({self.input_dim} features)")
                    try:
                        self._last_loaded_mtime = Path(path).stat().st_mtime
                    except Exception:
                        pass
                    break
                except Exception as e:
                    logger.warning(f"Failed to load {path}: {e}")

        if model is None:
            raise RuntimeError("No valid checkpoint found. Run training first.")

        # Apply dynamic quantization for CPU inference speed
        if self.device.type == "cpu":
            model = torch.quantization.quantize_dynamic(
                model, {torch.nn.Linear, torch.nn.LSTM}, dtype=torch.qint8
            )
            logger.info("Applied INT8 quantization for CPU inference.")

        return model

    def push_tick(self, features: list[float]) -> dict:
        """
        Push a new feature vector and get an immediate prediction.

        Args:
            features: List of float values, length must match input_dim.

        Returns:
            dict with keys: direction, confidence, probabilities, return_forecast,
                            buffer_fill_pct, raw_logits
        """
        # Check for model updates every 50 ticks (to avoid excessive stat calls)
        if self._ticks_received % 50 == 0:
            self._check_and_reload_model()

        with self._lock:
            feat_arr = np.array(features, dtype=np.float32)

            # Handle dimension mismatch gracefully
            if len(feat_arr) < self.input_dim:
                feat_arr = np.pad(feat_arr, (0, self.input_dim - len(feat_arr)))
            elif len(feat_arr) > self.input_dim:
                feat_arr = feat_arr[:self.input_dim]

            # Roll buffer: drop oldest, append new
            self._buffer = np.roll(self._buffer, -1, axis=0)
            self._buffer[-1] = feat_arr
            self._ticks_received += 1

            if self._ticks_received >= self.sequence_length:
                self._buffer_ready = True

            fill_pct = min(self._ticks_received / self.sequence_length * 100, 100.0)

        # Run inference
        tensor = torch.tensor(self._buffer, dtype=torch.float32).unsqueeze(0).to(self.device)

        with torch.no_grad():
            output = self.model(tensor, return_gate_weights=True) if hasattr(self.model, "use_vsn") and self.model.use_vsn else self.model(tensor)

        # Handle multi-task (dict/tuple) and single-head (tensor) outputs
        quantiles_pct = None
        top_feature_indices = None

        if isinstance(output, dict):
            logits = output["class_logits"]
            return_pred = output.get("return_pred", torch.zeros(1))
            return_forecast = float(return_pred.squeeze().cpu())
            quantiles = output.get("quantiles")
            if quantiles is not None:
                q_arr = quantiles.squeeze().cpu().numpy()
                quantiles_pct = {
                    "q10": round(float(q_arr[0]) * 100, 6),
                    "q50": round(float(q_arr[1]) * 100, 6),
                    "q90": round(float(q_arr[2]) * 100, 6),
                }
            gate_weights = output.get("gate_weights")
            if gate_weights is not None:
                avg_gates = gate_weights.mean(dim=1).squeeze().cpu().numpy()
                top_feature_indices = [int(i) for i in np.argsort(avg_gates)[-5:][::-1]]
        elif isinstance(output, tuple):
            logits, return_pred = output
            return_forecast = float(return_pred.squeeze().cpu())
        else:
            logits = output
            return_forecast = 0.0

        probs = torch.softmax(logits, dim=-1).squeeze().cpu().numpy()
        pred_class = int(np.argmax(probs))
        direction = LABEL_MAP[pred_class]
        confidence = float(probs[pred_class])
        is_actionable = bool(confidence >= 0.65 and pred_class != 1)

        result_dict = {
            "direction": direction,
            "confidence": round(confidence, 4),
            "is_actionable": is_actionable,
            "probabilities": {
                "DOWN": round(float(probs[0]), 4),
                "FLAT": round(float(probs[1]), 4),
                "UP":   round(float(probs[2]), 4),
            },
            "return_forecast_pct": round(return_forecast * 100, 6),
            "buffer_fill_pct": round(fill_pct, 1),
            "buffer_ready": self._buffer_ready,
            "ticks_received": self._ticks_received,
        }
        if quantiles_pct is not None:
            result_dict["quantiles_pct"] = quantiles_pct
        if top_feature_indices is not None:
            result_dict["top_feature_indices"] = top_feature_indices

        return result_dict

    def get_status(self) -> dict:
        """Return predictor health status."""
        return {
            "status": "ready" if self._buffer_ready else "warming_up",
            "device": str(self.device),
            "input_dim": self.input_dim,
            "sequence_length": self.sequence_length,
            "ticks_received": self._ticks_received,
            "buffer_fill_pct": round(
                min(self._ticks_received / self.sequence_length * 100, 100.0), 1
            ),
        }

    def reset_buffer(self):
        """Clear the rolling buffer (e.g., after a market session break)."""
        with self._lock:
            self._buffer = np.zeros(
                (self.sequence_length, self.input_dim), dtype=np.float32
            )
            self._buffer_ready = False
            self._ticks_received = 0
        logger.info("Buffer reset.")

    def _check_and_reload_model(self):
        """Check if checkpoint file on disk has changed, and reload if so."""
        try:
            path = Path(self.checkpoint_path)
            if path.exists():
                mtime = path.stat().st_mtime
                if mtime > self._last_loaded_mtime:
                    logger.info(f"Model update detected on disk. Hot-reloading from {self.checkpoint_path}...")
                    new_model = self._load_model(self.checkpoint_path)
                    with self._lock:
                        self.model = new_model
                    logger.info("Hot-reload complete. Model updated.")
        except Exception as e:
            logger.warning(f"Failed to check/hot-reload model: {e}")
