# Flux architecture and data

Flux's core model is [`LOBTransformer`](../src/models/lob_transformer.py), a custom PyTorch architecture inspired by the Temporal Fusion Transformer. It combines recurrent sequence encoding with feature selection and attention and has two prediction heads.

## Input data and features

[`FeatureEngineer`](../src/data/features.py) accepts depth snapshots with a millisecond `timestamp` and `bid_price_N`, `ask_price_N`, `bid_qty_N`, and `ask_qty_N` columns for levels 1 through 20. Optional trades supply `timestamp`, `quantity`, and `is_buyer_maker` for trade-flow calculations.

The default `get_feature_names()` returns **92 ordered features**, excluding `timestamp` and `mid_price`:

| Group | Count | Contents |
| --- | ---: | --- |
| Order book imbalance | 4 | Depths 1, 5, 10, and 20 |
| Spread, pressure, flow, volatility | 6 | Spread, volume imbalance ratio, bid pressure, ask pressure, trade-flow imbalance, realized volatility |
| Raw book features | 80 | Bid price, ask price, bid quantity, ask quantity for each of 20 levels |
| Depth totals | 2 | Total bid and ask quantities |

Always obtain column order from `get_feature_names()`. The `features.num_features: 90` configuration entry and some 93-feature comments are stale; standard training derives model width from the computed matrix. The DeepLOB raw-feature baseline takes the first 40 raw features, corresponding to 10 levels.

Training and tick replay use [`RollingNormaliser`](../src/data/normalisation.py): rolling quantity statistics with an expanding-window fallback, and replacement of non-finite values with zero. Its default window is 36,000 steps. Price features are already divided by mid-price during extraction and are divided again by standard training/feeder normalization calls. Match this behavior when serving existing checkpoints; see [preprocessing limitations](limitations.md#data-and-evaluation).

## Forward pass

Input shape is `(B, T, F)`: batch size, sequence length, and feature count. Standard training uses `F=92`, `T=100`, and hidden width `D=64`.

1. **Variable Selection Network:** each feature passes through its own gated residual network. Another network produces softmax feature weights per timestep. The weighted combination is projected to width `D`. With `use_vsn=False`, a linear `F -> D` projection replaces this path.
2. **Learnable positional encoding:** a trainable embedding of shape `(1, max_seq_len, D)` is added to the sequence, followed by dropout. The default maximum length is 500.
3. **LSTM encoder:** a unidirectional, two-layer LSTM encodes local temporal structure. Its default hidden width is 64.
4. **Post-LSTM gated residual block:** transforms the recurrent output using gating, a residual connection, and layer normalization.
5. **Multi-head self-attention:** four heads attend over the supplied historical window. There is no causal mask within that window; inputs must contain only observations available at prediction time.
6. **Residual fusion:** attention output is added to the post-LSTM representation and passed through another gated residual block.
7. **Dual heads:** the final timestep feeds separate dropout/linear/ReLU/linear heads for direction logits and a signed return estimate.

The returned dictionary contains:

| Key | Shape | Meaning |
| --- | --- | --- |
| `class_logits` | `(B, 3)` | Unnormalized DOWN, FLAT, UP scores |
| `return_pred` | `(B, 1)` | Signed fractional return |
| `attention_weights` | `(B, heads, T, T)` | Included when `return_attention=True` |
| `gate_weights` | `(B, T, F)` | Included when `return_gate_weights=True` and VSN is enabled |

Softmax is applied to logits during prediction. Feature gates and attention weights support inspection of model behavior; they are not causal explanations of market movement.

## Targets and alignment

[`LabelConstructor`](../src/data/labels.py) uses mid-price, the average of best bid and ask, to define:

```text
r[t] = (mid[t + k] - mid[t]) / mid[t]
```

With the defaults `k=100` and threshold `0.0001`:

| Class ID | Direction | Rule |
| --- | --- | --- |
| 0 | DOWN | `r[t] < -0.0001` |
| 1 | FLAT | `-0.0001 <= r[t] <= 0.0001` |
| 2 | UP | `r[t] > 0.0001` |

The final `k` rows have no valid future target and are masked out. [`LOBDataset`](../src/data/dataset.py) pairs `features[i:i+T]` with the target at `i+T`, one step after the last input row. At 100 ms spacing, the target return spans 10 seconds starting one tick after the input window. Serving does not explicitly account for this offset.

## Training objective

The standard [`CombinedLoss`](../src/models/losses.py) is:

```text
loss = alpha * weighted_cross_entropy + (1 - alpha) * smooth_l1
```

`alpha=0.6` by default. Cross-entropy uses inverse-frequency class weights, and Smooth L1 trains the regression head. The YAML `loss_beta` value is not passed separately: the implementation derives it as `1 - alpha`.

The separate `power_train.py` workflow uses focal loss with label smoothing plus regression loss. See [training](training.md).

## Baselines and extensions

- [`DeepLOB`](../src/models/deeplob.py): convolutional blocks, an Inception module, an LSTM, and a classification head.
- [`DeepLOBMultiTask`](../src/models/deeplob_mt.py): the DeepLOB backbone with an additional regression head.
- [`ExpandedFeatureFoundry`](../src/data/features_foundry.py), selective classification, backtesting, and drift detection are experimental extensions. The 128-feature, three-head `FluxTFT` runner imports two model files absent from Git tracking and is not a reproducible clean-clone workflow; see [limitations](limitations.md#experimental-model-files).
