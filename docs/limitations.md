# Flux implementation notes and known limitations

These notes describe currently tracked code and distinguish the reproducible core workflow from experimental extensions. The documentation update does not change training or inference behavior.

## Experimental model files

`scripts/run_flux_pipeline.py` and `tests/test_flux.py` import `models.flux_tft` and `models.flux_losses`. Neither module is tracked in the repository. Local copies can exist without appearing in `git status` because the broad `models/` ignore rule also matches `src/models/`. Existing tracked model files remain tracked, but new ones can be hidden by that rule.

A fresh clone cannot run the experimental 128-feature, three-head pipeline or collect the full test suite. The core `LOBTransformer`, DeepLOB models, and their tests are tracked. The expanded feature foundry, selective classification, backtesting, and drift utilities are present, but do not supply the missing model.

## Data and evaluation

- **Preprocessing:** feature extraction divides raw prices by mid-price; standard training/feeder normalization divides them again. Preserve compatibility for existing checkpoints; changing this requires retraining and reevaluation.
- **Split boundaries:** labels are computed on the full series before chronological splitting. Samples near a training or validation boundary can use future prices from the next split. Purging the label horizon at boundaries is not implemented.
- **Class weights:** training derives weights from all valid labels before splitting, rather than training labels alone.
- **Target alignment:** a dataset window is paired with a target one tick after its last input. The API does not explicitly model this offset.
- **Result provenance:** the checked-in power-training artifact uses synthetic data. It is not a live-market or profitability benchmark. Standard training and ablation summaries report validation metrics; power training separately reports test classification metrics.
- **Baseline workflows:** standalone `train_deeplob.py` has duplicate/unsupported constructor arguments. Use the ablation runner for baseline training. Experiment 3 silently changes the requested engineered-feature comparison to 40 raw features after logging a warning.
- **Baseline claims:** baseline implementations and benchmarking scripts are included, but the power-training JSON alone does not demonstrate superiority over DeepLOB.

## Serving and dashboard

- **Checkpoint compatibility:** fixed fallback order, architecture assumptions, and non-strict weight loading require checking startup logs. The loader can retain a model object after an unsuccessful load. Missing weights, including a single-task DeepLOB loaded as multi-task, must not be treated as a validated model.
- **Warmup and validation:** inference runs on a partly zero-filled buffer before 100 ticks. Incorrect feature lengths are padded or truncated instead of rejected.
- **Shared state:** a process-level buffer is shared across clients and symbols. Multiple workers have independent state; concurrent streams are not isolated.
- **Hot reload:** the file check watches the originally configured checkpoint path, which can differ from the selected fallback. Reload is not guaranteed for every selected checkpoint.
- **SSE cursor:** tracking deque length can stop new prediction delivery once the 500-entry history fills.
- **Frontend:** both pages hard-code `http://localhost:8000` and generate random demo predictions when disconnected. Some displayed values are presentation content rather than measured results. Dashboard animation alone does not establish a backend connection.
- **Deployment:** the API has no authentication and permits wildcard CORS. Public hosting requires access controls, origin configuration, and a shared-state strategy. No active Oracle Cloud or Vercel deployment is established by the repository.

## Export and configuration

Export serializes a Python model under a TorchScript-like filename, has no ONNX option, and benchmarks with the wrong feature width. See [quantization and export](inference.md#quantization-and-export). Automatic dynamic CPU quantization in the predictor is a separate implemented path.

Configuration is not fully centralized: the computed feature count is 92 despite the YAML value, API checkpoint selection is hard-coded, regression loss weight is derived as `1 - alpha`, and ablation uses its own experiment definitions and one configured project seed. Check each entry point before assuming a YAML change affects runtime behavior.

## Naming and scope

Flux is the project name. Class names, package metadata, checkpoint names, and some API/frontend strings retain `LOB-Transformer`. The docs preserve these identifiers where needed to run the implementation. No trained weights, datasets, unpublished experimental source, or deployment credentials are included in this documentation update.
