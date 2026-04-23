# LOB-Transformer: Multi-Task Mid-Price Prediction

> Market Microstructure Prediction via Order Book Imbalance + Transformer

A multi-task Temporal Fusion Transformer for BTC/USDT mid-price direction and magnitude prediction from limit order book (LOB) snapshots. Designed to outperform DeepLOB (Zhang et al., 2019) with built-in interpretability through Variable Selection Networks and attention weight analysis.

## Architecture

```
Raw LOB Snapshots (100ms) → Feature Engineering (90+ features)
    → Input Projection → Learnable Positional Encoding
    → Variable Selection Network (feature importance)
    → LSTM Encoder (local temporal patterns)
    → Multi-Head Self-Attention (long-range dependencies)
    → Gated Residual Connections
    → Classification Head (up/flat/down) + Regression Head (return magnitude)
```

## Project Structure

```
├── config/config.yaml          # Central configuration
├── src/
│   ├── data/                   # Data collection, features, dataset
│   ├── models/                 # DeepLOB, LOB-Transformer
│   ├── training/               # Trainer, evaluation, ablation
│   ├── inference/              # TorchScript, quantisation
│   └── visualisation/          # Attention heatmaps, feature importance
├── scripts/                    # Training entry points
├── tests/                      # Unit tests
├── notebooks/                  # EDA, analysis
├── server/                     # FastAPI inference server
└── dashboard/                  # Next.js real-time dashboard
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt
pip install -e .

# Run tests
pytest tests/ -v

# Train DeepLOB baseline (with synthetic data)
python scripts/train_deeplob.py --num-snapshots 100000

# Train LOB-Transformer
python scripts/train_transformer.py --num-snapshots 100000

# Start live data collection (Binance WebSocket)
python -m data.collector
```

## Models

| Model | Description | Key Feature |
|-------|-------------|-------------|
| **DeepLOB** | CNN + Inception + LSTM (Zhang et al., 2019) | Baseline reproduction |
| **DeepLOB-MT** | DeepLOB + regression head | Multi-task extension |
| **LOB-Transformer** | TFT-inspired with VSN + attention | Interpretable, multi-task |

## Metrics

- **F1 Macro** — Lead metric (handles class imbalance)
- **MCC** — Matthews Correlation Coefficient (robust 3-class metric)
- **Directional Accuracy** — Quality of actionable signals only
- **MAE + Spearman ρ** — Regression head performance

## Tech Stack

- **ML**: PyTorch 2.x, scikit-learn
- **Data**: Binance WebSocket, Parquet, pandas
- **Tracking**: TensorBoard
- **Production**: FastAPI, Next.js 15, lightweight-charts
- **Deployment**: Oracle Cloud VM (inference), Vercel (dashboard)

## Paper

*"LOB-Transformer: Multi-Task Mid-Price Prediction via Variable-Selection Attention on Limit Order Book Snapshots"*

Target venues: NeurIPS 2026 FinML Workshop, ICAIF 2026
