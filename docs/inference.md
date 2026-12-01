# Flux inference and API

[`src/api/main.py`](../src/api/main.py) exposes FastAPI routes backed by [`LOBPredictor`](../src/api/predictor.py). The predictor maintains a rolling feature window and predicts each time a tick arrives. Start one local worker from the repository root after training a compatible checkpoint:

```bash
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Interactive schemas are available at [Swagger UI](http://127.0.0.1:8000/docs). Model loading happens at startup; weights are not bundled with the repository.

## Checkpoint selection

The API initializes a 100-step buffer and a nominal 92-feature predictor. The loader searches these paths in order:

1. `checkpoints/flux_tft_best.pt` (experimental architecture; model source is not tracked).
2. `checkpoints/power_model_swa.pt`.
3. `checkpoints/power_model_best.pt`.
4. `checkpoints/transformer_full_best.pt`.
5. `checkpoints/deeplob_base_best.pt`.

Power-training checkpoints include arguments used to reconstruct hidden width and head count. For the standard full Transformer, the loader assumes 92 features, width 64, four heads, two LSTM layers, and VSN enabled. Arbitrary no-VSN or differently configured checkpoints are not automatically compatible.

Ordinary Transformer training writes `checkpoints/lob_transformer_best.pt`, outside the fallback list. To serve a default run, either train ablation experiment 5 or copy the default checkpoint to the recognized filename **if the destination does not already exist**:

```python
from pathlib import Path

source = Path("checkpoints/lob_transformer_best.pt")
destination = Path("checkpoints/transformer_full_best.pt")
contents = source.read_bytes()
with destination.open("xb") as output:
    output.write(contents)
```

This applies only to the default architecture. Higher-priority checkpoints still take precedence. Confirm the loaded path in startup logs and query `/status`; the `/` endpoint's model label is static.

Loading uses `strict=False`, and the fallback loop can retain a model object after a failed load. Investigate load warnings rather than treating startup as proof of compatibility. In particular, a classification-only DeepLOB checkpoint is reconstructed as multi-task and does not supply trained regression weights.

## Feature requests

Send **precomputed, normalized features**, in training order, rather than raw prices or order-book JSON. The default Transformer expects the ordered 92-value vector from `FeatureEngineer.get_feature_names()`. `/status` reports the loaded `input_dim` and `sequence_length`.

Optional fields are `symbol` and `timestamp_ms`. Symbol defaults to `BTCUSDT`; responses currently use server time even when a client timestamp is supplied.

For synthetic replay using the training preprocessing:

```bash
python scripts/feed_ticks.py --url http://127.0.0.1:8000/predict --interval 0.1 --limit 1000
```

This standalone Python example checks the HTTP contract with a zero vector of the loaded width. Its output is only a connectivity check:

```python
import json
from urllib.request import Request, urlopen

base = "http://127.0.0.1:8000"
with urlopen(base + "/status") as response:
    status = json.load(response)

payload = {"features": [0.0] * status["input_dim"], "symbol": "BTCUSDT"}
request = Request(
    base + "/predict",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urlopen(request) as response:
    print(json.load(response))
```

Responses include `direction`, `confidence`, `probabilities`, `return_forecast_pct`, `buffer_fill_pct`, `buffer_ready`, `ticks_received`, `latency_ms`, `timestamp_ms`, and `symbol`. The predictor also supplies `is_actionable` and, for VSN models, `top_feature_indices`. These are feature indices, not names. Optional quantile fields belong to the experimental architecture, not the core dual-head model.

Class IDs are DOWN=0, FLAT=1, UP=2. Confidence is the largest softmax probability. `return_forecast_pct` is the signed fractional prediction multiplied by 100. `is_actionable` means a non-FLAT prediction with confidence at least 0.65; it does not imply a profitable trade.

## Endpoints

| Method | Path | Behavior |
| --- | --- | --- |
| GET | `/` | Service metadata; static model label |
| GET | `/status` | Device, input width, sequence length, buffer fill |
| POST | `/predict` | Append one feature vector and predict |
| POST | `/predict/batch` | Process `{"ticks": [...]}` sequentially; 1–1,000 ticks |
| GET | `/stream` | Server-Sent Events: connection, predictions, heartbeats |
| POST | `/reset` | Clear the predictor buffer and tick count |
| GET | `/metrics` | JSON counters, direction distribution, average latency, status |
| GET | `/history?limit=50` | Recent predictions from a deque of capacity 500 |

`/metrics` returns JSON, not Prometheus exposition text. `/reset` leaves history and aggregate metrics intact.

The buffer starts with zeros and fills after 100 ticks. Predictions are returned during warmup; use `buffer_ready` to identify a complete window. Incorrect feature lengths are silently padded or truncated, so clients must validate width and order themselves.

One buffer is shared by all symbols and clients in a server process. Keep one ordered stream on a single worker for this workflow; the service does not isolate multiple symbols.

## Streaming

Browser clients can subscribe with:

```javascript
const stream = new EventSource("http://127.0.0.1:8000/stream");
stream.onmessage = (event) => {
  const message = JSON.parse(event.data);
  if (message.direction) console.log(message);
};
// Call stream.close() when the client disconnects.
```

The endpoint polls history every 100 ms. Its cursor uses deque length, which stops increasing at 500 entries; prediction delivery can stall once history fills. `/predict`, `/metrics`, and `/history` remain separate ways to inspect results. This is a known event-delivery limitation.

## Quantization and export

On CPU, the predictor applies `torch.quantization.quantize_dynamic` to `Linear` and `LSTM` modules with `torch.qint8`. GPU inference does not use that path. The API loads training checkpoints and quantizes in memory; it does not consume the export script's quantized artifact. Measure speed and accuracy effects on the intended hardware and dataset.

[`scripts/export_model.py`](../scripts/export_model.py) accepts `--checkpoint`, `--output-dir`, `--seq-len`, and `--input-dim`, with these current constraints:

- `model_scripted.pt` is saved with `torch.save(model)`. It is a serialized Python/PyTorch model, not TorchScript, despite its filename and log messages.
- `model_quantized.pt` contains a quantized state dictionary and is not interchangeable with a float training checkpoint.
- Architecture reconstruction is hard-coded to the standard 92-feature, width-64, four-head Transformer or a 40-feature DeepLOB multi-task model.
- The benchmark always uses a `(1, 100, 93)` dummy input, incompatible with either reconstructed model. Files can be saved before benchmarking fails.
- There is no implemented `--format onnx` option, although the source usage text mentions one.

The documented local workflow uses automatic CPU quantization in the API. Correct the export shape and implement the desired serialization format before using export as a deployment step.

For dashboard connection behavior and build commands, see the [frontend guide](../frontend/README.md).
