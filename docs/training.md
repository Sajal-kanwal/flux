# Flux training and evaluation

Install dependencies and the editable package as described in the [README](../README.md#getting-started). Run commands from the repository root. Standard scripts read [`config/config.yaml`](../config/config.yaml); `power_train.py` has its own CLI configuration.

## Data sources

Training defaults to [`SyntheticLOBGenerator`](../src/data/synthetic.py). Synthetic results support development and comparison within the generator's assumptions; they do not measure performance on a live exchange.

Collect Binance depth, aggregated trade, and book-ticker streams into Parquet files:

```bash
python -m data.collector --symbol btcusdt --depth 20 --output data/raw --duration 3600
```

The collector requires network access and exchange availability. Omit `--duration` for continuous collection. [`ParquetLoader`](../src/data/loader.py) reads the stored format. After collecting sufficient history:

```bash
python scripts/train_transformer.py --use-real-data
python scripts/run_ablation.py --use-real-data --experiments 1
python scripts/run_ablation.py --use-real-data --experiments 1 5
```

The collector writes to disk; it does not automatically send live features to FastAPI. The supplied API feeder uses synthetic data.

## Standard training

```bash
python scripts/train_transformer.py --num-snapshots 100000
python scripts/train_transformer.py --no-vsn --num-snapshots 100000
python scripts/train_transformer.py --n-heads 8 --seq-len 200 --num-snapshots 100000

python scripts/run_ablation.py --experiments 1 --num-snapshots 100000
python scripts/run_ablation.py --experiments 2 --num-snapshots 100000
```

Use ablation experiment 1 for classification-only DeepLOB and experiment 2 for the dual-head baseline; both use 40 raw features. The standalone `train_deeplob.py` currently passes duplicate `input_features` arguments and an unsupported `inception_kernels` configuration key to model construction. It needs correction before use. Its `--use-engineered` option selects 92 features, but the current CNN expects 40.

The shared trainer uses AdamW, cosine annealing, gradient clipping, TensorBoard logging, and early stopping on validation macro F1. Defaults are:

| Setting | Value |
| --- | --- |
| Sequence length / lookahead | 100 / 100 steps |
| Batch size | 256 |
| Learning rate / weight decay | `1e-4` / `1e-5` |
| Maximum epochs / patience | 100 / 10 |
| Gradient norm limit | 1.0 |
| Classification loss weight | 0.6 |
| Chronological train / validation / test split | 70% / 15% / 15% |

Not every YAML option controls every entry point. For example, the ordinary Transformer script uses default split ratios and normalization settings, selects its device automatically, and uses zero DataLoader workers. The shared trainer constructs AdamW and cosine annealing directly; `warmup_epochs` does not enable warmup there. The YAML ablation list and seed list are not automatically iterated by the ablation runner.

Checkpoints go to `checkpoints/<experiment_name>_best.pt`; TensorBoard events go to `runs/<experiment_name>/`. The default Transformer run produces `lob_transformer_best.pt`; flags add experiment-name suffixes. Standard training scripts construct test loaders but return best **validation** metrics without a final test pass.

## Baseline and ablation benchmarking

```bash
# Baseline and full Transformer, using quick mode
python scripts/run_ablation.py --quick --experiments 1 5

# All nine experiments on a specified synthetic dataset
python scripts/run_ablation.py --num-snapshots 100000
```

Quick mode overrides the synthetic dataset size to 50,000 and caps each experiment at 10 epochs. The default full run uses 800,000 snapshots. Definitions live in [`scripts/run_ablation.py`](../scripts/run_ablation.py):

| ID | Name | Change |
| --- | --- | --- |
| 1 | `deeplob_base` | Raw features, classification only |
| 2 | `deeplob_mt` | Raw features, dual heads |
| 3 | `deeplob_engineered` | Requests engineered features, but falls back to 40 raw features |
| 4 | `transformer_no_vsn` | Disable feature selection |
| 5 | `transformer_full` | VSN, four heads, 100-step context |
| 6 | `transformer_heads_1` | One attention head |
| 7 | `transformer_heads_8` | Eight attention heads |
| 8 | `transformer_seq_50` | 50-step context |
| 9 | `transformer_seq_200` | 200-step context |

The runner reuses prepared data, writes `results/ablation_summary.csv`, and records best validation metrics. Experiment 3 is currently not an engineered-feature comparison: the code overrides it to 40 raw inputs even though its result label still says engineered. Experiment 5 produces `checkpoints/transformer_full_best.pt`, which the API can discover. Individual experiment failures are caught, so inspect the summary for `FAILED` entries even if the process completes.

## Advanced training

[`scripts/power_train.py`](../scripts/power_train.py) adds focal loss, label smoothing, weighted sampling, CUDA mixed precision, gradient accumulation, learning-rate warmup, and stochastic weight averaging (SWA). It generates synthetic data internally and performs a final test evaluation of the best validation checkpoint.

To use the CLI settings recorded in the checked-in result artifact:

```bash
python scripts/power_train.py --snapshots 100000 --epochs 40 --batch-size 256 --accum-steps 4 --lr 0.0003 --d-model 64 --n-heads 4 --swa-start 28 --no-compile --seed 42
```

Matching arguments does not guarantee identical metrics across hardware, dependencies, and code revisions. Script defaults are larger: 500,000 snapshots, 60 epochs, hidden width 128, and eight heads. Use `--help` for all options.

Outputs include:

- `checkpoints/power_model_best.pt`: best validation macro-F1 checkpoint, including CLI arguments.
- `checkpoints/power_model_swa.pt`: averaged weights, when training reaches SWA.
- `results/power_train_results.json`: validation and test metrics, arguments, parameter count, and elapsed time. A new run overwrites the existing file.

Final test metrics evaluate `power_model_best.pt`, while the API prefers `power_model_swa.pt` when both exist. Evaluate SWA separately before attributing those results to the served model.

## Evaluation and reproducibility

[`Evaluator`](../src/training/evaluate.py) computes accuracy, macro and weighted F1, per-class precision/recall/F1, MCC, and a confusion matrix. Directional accuracy excludes FLAT predictions but has no confidence cutoff. MAE and Spearman correlation require both regression arrays; the saved power-training artifact contains classification metrics only.

Recorded test macro F1 is `0.3492`, MCC is `0.0523`, and FLAT-class F1 is `0.0263`. Report these alongside overall accuracy to make class imbalance visible. See the [results table](../README.md#recorded-results) and [source artifact](../results/power_train_results.json).

Splits are chronological but do not purge labels whose lookahead crosses boundaries. Class weights are computed before splitting. Evaluation should not be described as fully leakage-free; see [limitations](limitations.md#data-and-evaluation).

## Tests

Run the tracked core tests:

```bash
python -m pytest tests/test_models.py tests/test_features.py tests/test_dataset.py -q
```

`python -m pytest tests/ -q` also collects experimental tests that import untracked model modules. A clean clone cannot collect that suite until those modules are supplied.
