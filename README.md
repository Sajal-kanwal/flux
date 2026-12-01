# Flux

**Transformer-based financial market prediction with PyTorch and FastAPI.**

Flux predicts short-term BTC/USDT mid-price direction and signed returns from limit order book (LOB) snapshots. Its custom, Temporal Fusion Transformer-inspired architecture combines a Variable Selection Network, LSTM encoder, multi-head self-attention, learnable positional encoding, gated residual connections, and dual classification and regression heads.

The repository includes data collection and feature engineering, model training, DeepLOB baseline benchmarking, performance evaluation, dynamic INT8 quantization, a FastAPI inference service, and a Next.js dashboard. The core Python model retains the class name `LOBTransformer`.

## Architecture

```mermaid
flowchart TD
    A[LOB snapshots and trades] --> B[Feature engineering and normalization]
    B --> C[92 features per timestep]
    C --> D[Variable Selection Network and projection]
    D --> E[Learnable positional encoding]
    E --> F[Two-layer LSTM encoder]
    F --> G[Gated residual block]
    G --> H[Multi-head self-attention]
    G --> I[Residual addition and gated residual block]
    H --> I
    I --> J[Final timestep representation]
    J --> K[Classification: DOWN / FLAT / UP]
    J --> L[Regression: signed future return]
```

The default model uses a 100-step input window, hidden width 64, and four attention heads. At a 100 ms snapshot interval, the input spans 10 seconds; labels use a 100-step lookahead. Disabling the VSN replaces feature selection with a linear projection. See [architecture and data](docs/architecture.md) for tensor shapes, feature ordering, and target alignment.

## Getting started

Use Python 3.10 or newer. Run backend commands from the repository root. Training scripts select CUDA when available and otherwise use CPU.

```bash
git clone https://github.com/Sajal-kanwal/flux.git
cd flux
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install dependencies and run the core tests:

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest tests/test_models.py tests/test_features.py tests/test_dataset.py -q
```

The Python distribution is currently named `lob-transformer` in `setup.py`; the project name is **Flux**. The experimental `tests/test_flux.py` imports model modules that are not tracked in this repository; see [known limitations](docs/limitations.md).

## Train and benchmark

```bash
# Classification-only DeepLOB baseline
python scripts/run_ablation.py --experiments 1 --num-snapshots 100000

# DeepLOB with classification and regression heads
python scripts/run_ablation.py --experiments 2 --num-snapshots 100000

# Flux's core Transformer with VSN and dual heads
python scripts/train_transformer.py --num-snapshots 100000

# Compare the baseline and full Transformer in quick mode
python scripts/run_ablation.py --quick --experiments 1 5

# Inspect training curves
tensorboard --logdir runs
```

These commands use synthetic data. Quick ablation mode uses 50,000 snapshots and up to 10 epochs; it still performs training. Standard training uses [config/config.yaml](config/config.yaml), including up to 100 epochs and early stopping. See [training and evaluation](docs/training.md) for real-data collection, ablations, advanced training, and checkpoint names.

## Run inference and the dashboard

Train experiment 5 above to create `checkpoints/transformer_full_best.pt`, or use a compatible power-training checkpoint. Weights are not distributed with the repository. The ordinary Transformer training script writes a different filename; see [checkpoint selection](docs/inference.md#checkpoint-selection).

Start the API:

```bash
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

In a second terminal, feed normalized synthetic features into the API:

```bash
python scripts/feed_ticks.py --interval 0.1 --limit 1000
```

In a third terminal, start the frontend with Node.js 20.9+ and npm:

```bash
cd frontend
npm ci
npm run dev
```

Open the [dashboard](http://localhost:3000), [terminal](http://localhost:3000/terminal), or [interactive API documentation](http://127.0.0.1:8000/docs). The dashboard generates simulated predictions when the API is offline. CPU inference automatically applies dynamic INT8 quantization to linear and LSTM layers. See [inference](docs/inference.md) for API contracts and export limitations.

## Recorded results

The checked-in [power-training results](results/power_train_results.json) record a **synthetic-data** run with 100,000 snapshots, 40 epochs, seed 42, hidden width 64, four heads, and 977,844 parameters. These are existing results, not a new benchmark or evidence of live trading performance.

| Metric | Best validation checkpoint | Test set |
| --- | ---: | ---: |
| Accuracy | 54.09% | 50.18% |
| Macro F1 | 0.3721 | 0.3492 |
| Matthews correlation coefficient | 0.1414 | 0.0523 |
| Directional accuracy | 56.76% | 52.16% |

Directional accuracy here means accuracy among UP or DOWN predictions, with no confidence threshold. The evaluator also supports MAE and Spearman correlation when regression arrays are supplied. No comparative DeepLOB result table is included in this artifact, so it does not establish that Flux outperforms the baseline.

## Repository layout

```text
config/config.yaml       Shared configuration for standard training
src/data/                Collection, synthetic data, features, labels, datasets
src/models/              LOBTransformer, DeepLOB, dual-head baseline, components
src/training/            Trainer and classification/regression metrics
src/evaluation/          Selective classification, backtesting, drift utilities
src/api/                 FastAPI routes and stateful predictor
scripts/                 Training, ablation, tick replay, export entry points
frontend/                Next.js dashboard and terminal
tests/                   Core tests and experimental Flux tests
results/                 Checked-in power-training result artifact
docs/                    Architecture, training, inference, limitations
Template/                UI design references
scratch/                 Inspection and development utilities
```

`src/inference/` and `src/visualisation/` contain package placeholders; serving lives in `src/api/` and export code in `scripts/export_model.py`.

## Documentation

- [Architecture and data](docs/architecture.md): components, features, labels, and loss.
- [Training and evaluation](docs/training.md): commands, experiments, configuration, and metrics.
- [Inference and API](docs/inference.md): checkpoints, requests, streaming, and quantization.
- [Frontend guide](frontend/README.md): setup, routes, and connection behavior.
- [Known limitations](docs/limitations.md): reproducibility and integration issues.
