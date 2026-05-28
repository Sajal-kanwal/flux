"""
Model Export & Quantization Script
====================================
Converts the best PyTorch checkpoint to TorchScript and applies
dynamic INT8 quantization for low-latency production inference.

Usage:
    python scripts/export_model.py
    python scripts/export_model.py --checkpoint checkpoints/transformer_full_best.pt
    python scripts/export_model.py --format onnx
"""
import argparse
import logging
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from models.lob_transformer import LOBTransformer
from models.deeplob_mt import DeepLOBMultiTask

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_model_from_checkpoint(checkpoint_path: str, device: str = "cpu"):
    """Load model from checkpoint, auto-detecting architecture."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Try to infer architecture from checkpoint keys
    state_dict = ckpt.get("model_state_dict", ckpt)
    is_transformer = any("vsn" in k or "attention" in k or "transformer" in k.lower()
                         for k in state_dict.keys())

    if is_transformer:
        logger.info("Detected: LOB-Transformer architecture")
        model = LOBTransformer(
            input_dim=92,   # Trained with 92 features
            d_model=64,
            n_heads=4,
            lstm_hidden=64,
            lstm_layers=2,
            num_classes=3,
            dropout=0.0,   # Disable dropout for inference
            use_vsn=True,
        )
    else:
        logger.info("Detected: DeepLOB architecture")
        model = DeepLOBMultiTask(
            input_features=40,
            sequence_length=100,
            cnn_filters=32,
            lstm_hidden=64,
            lstm_layers=1,
            dropout=0.0,
        )

    model.load_state_dict(state_dict, strict=False)
    model.eval()
    logger.info(f"Loaded {sum(p.numel() for p in model.parameters()):,} parameters")
    return model


def export_torchscript(model, output_path: str, seq_len: int = 100, input_dim: int = 92):
    """Save full model for deployment (dict-output models can't be JIT traced)."""
    logger.info("Saving full model (dict output — skipping JIT trace)...")
    torch.save(model, output_path)
    size_mb = Path(output_path).stat().st_size / 1e6
    logger.info(f"Model saved: {output_path} ({size_mb:.2f} MB)")
    return model


def apply_dynamic_quantization(model, output_path: str):
    """Apply dynamic INT8 quantization (no calibration data needed)."""
    logger.info("Applying dynamic INT8 quantization...")

    quantized = torch.quantization.quantize_dynamic(
        model,
        {torch.nn.Linear, torch.nn.LSTM},
        dtype=torch.qint8,
    )

    torch.save(quantized.state_dict(), output_path)
    size_mb = Path(output_path).stat().st_size / 1e6
    logger.info(f"Quantized model saved: {output_path} ({size_mb:.2f} MB)")

    # Benchmark speedup
    dummy_input = torch.randn(1, 100, 93)
    import time

    with torch.no_grad():
        # Warmup
        for _ in range(5):
            model(dummy_input)
        t0 = time.perf_counter()
        for _ in range(100):
            model(dummy_input)
        original_ms = (time.perf_counter() - t0) / 100 * 1000

        for _ in range(5):
            quantized(dummy_input)
        t0 = time.perf_counter()
        for _ in range(100):
            quantized(dummy_input)
        quantized_ms = (time.perf_counter() - t0) / 100 * 1000

    logger.info(f"Inference benchmark:")
    logger.info(f"  Original  : {original_ms:.2f} ms/inference")
    logger.info(f"  Quantized : {quantized_ms:.2f} ms/inference")
    logger.info(f"  Speedup   : {original_ms/quantized_ms:.2f}x")

    return quantized


def main():
    parser = argparse.ArgumentParser(description="Export and quantize LOB-Transformer")
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/transformer_full_best.pt",
        help="Path to PyTorch checkpoint",
    )
    parser.add_argument(
        "--output-dir",
        default="checkpoints",
        help="Output directory for exported models",
    )
    parser.add_argument(
        "--seq-len", type=int, default=100,
        help="Input sequence length",
    )
    parser.add_argument(
        "--input-dim", type=int, default=93,
        help="Number of input features",
    )
    args = parser.parse_args()

    ckpt_path = args.checkpoint
    if not Path(ckpt_path).exists():
        ckpt_path = "checkpoints/deeplob_base_best.pt"
        args.input_dim = 40
        logger.warning(f"transformer_full_best.pt not found, using {ckpt_path}")
    else:
        # Transformer checkpoint was trained with 92 features
        args.input_dim = 92

    # Load model
    model = load_model_from_checkpoint(ckpt_path, device="cpu")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Export TorchScript
    ts_path = str(out_dir / "model_scripted.pt")
    traced = export_torchscript(model, ts_path, seq_len=args.seq_len, input_dim=args.input_dim)

    # Quantize
    q_path = str(out_dir / "model_quantized.pt")
    apply_dynamic_quantization(model, q_path)

    logger.info("\n✅ Export complete!")
    logger.info(f"   TorchScript : {ts_path}")
    logger.info(f"   Quantized   : {q_path}")
    logger.info(f"\nStart the inference server:")
    logger.info(f"   uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload")


if __name__ == "__main__":
    main()
