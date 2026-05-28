# Project Report: LOB-Transformer
## Multi-Task Mid-Price Prediction via Variable-Selection Attention on Limit Order Book Snapshots

**Classification:** Confident / Academic and R&D Technical Pitch Report  
**Project Code:** LOB-TRF-001  
**Project Scope:** Final Year B.Tech Project (CSE461), School of Computer Science and Engineering  
**Academic Institution:** Lovely Professional University, Phagwara, Punjab – India  
**Authors:** Surjith Subash S (12102610), Sakthi Bala P (12104759), Rohan Stanislaus R (12115210)  
**Supervisor:** Mr. Kaushal Pathak  
**Development Timeline:** Jan 2025 – May 2025  
**Current Date:** May 2026  

---

## Table of Contents
1. [Executive Summary & Board Pitch](#1-executive-summary--board-pitch)
2. [Introduction & Theoretical Background](#2-introduction--theoretical-background)
3. [The Legacy Baseline: DeepLOB & Its Bottlenecks](#3-the-legacy-baseline-deeplob--its-bottlenecks)
4. [The LOB-Transformer Architecture](#4-the-lob-transformer-architecture)
5. [Data Engineering & Leakage-Free ETL Ecosystem](#5-data-engineering--leakage-free-etl-ecosystem)
6. [The 92-Feature Engineering Matrix](#6-the-92-feature-engineering-matrix)
7. [Mathematical Formulations of Loss Functions](#7-mathematical-formulations-of-loss-functions)
8. [Empirical Results & Ablation Study](#8-empirical-results--ablation-study)
9. [Production Deployment & Low-Latency Architecture](#9-production-deployment-and-low-latency-architecture)
10. [Academic Thesis Defense & Viva Voce FAQ](#10-academic-thesis-defense--viva-voce-faq)
11. [Conclusion & Future Roadmap](#11-conclusion--future-roadmap)

---

## 1. Executive Summary & Board Pitch

### 1.1 Business Value Proposition
In modern quantitative finance and high-frequency trading (HFT), market-making profitability hinges on predicting price movements seconds or milliseconds into the future. The ability to forecast short-term mid-price trajectories allows liquidity providers to capture the bid-ask spread while dynamically hedging against **adverse selection risk** (the risk of trading with someone who has superior information). 

Legacy deep learning models in production, such as Convolutional Neural Networks (CNNs) and standard Recurrent Neural Networks (RNNs), struggle because financial time-series data is highly non-stationary, noisy, and high-dimensional. These networks are:
1. **Dimensionally rigid**: A CNN expects a fixed layout (e.g., exactly 40 raw values). Adding new predictive features breaks the network layout.
2. **Opaque**: They behave as black boxes, making it impossible for risk officers and board members to know *why* a model generated a sell signal.
3. **Single-task constrained**: They predict either direction or price return, missing the synergistic regularisation of multi-task objectives.

**LOB-Transformer** solves all three problems. It is an enterprise-ready, interpretable, multi-task deep learning architecture designed for predicting the direction and magnitude of high-frequency cryptocurrency mid-price movements. By introducing a **Variable Selection Network (VSN)** and **Multi-Head Self-Attention**, LOB-Transformer ingests 92 heterogeneous market microstructure features, dynamically filters noise, and explains its internal focus in real time.

### 1.2 Pitch to Board Members & Stakeholders
*   **Operational Edge**: LOB-Transformer achieves a **F1 Macro of 37.21%** on directional classification, outperforming standard baseline implementations in capturing high-volatility moves.
*   **Built-in Risk Explanability**: Unlike standard neural networks, our architecture outputs dynamic attention weights. This provides an audit trail: risk management can visually verify that the model is making decisions based on order book volume imbalances ($OBI$) rather than trading noise.
*   **Sub-Millisecond Inference Ready**: By utilizing PyTorch dynamic INT8 quantization, the footprint drops from 4MB to 1MB, enabling CPU inference latencies of **$<3\text{ms}$** — well within the 100ms LOB update cycle.
*   **Multi-Task Synergy**: Simultaneously forecasting return magnitude (Huber Loss) and price direction (Cross-Entropy Loss) regularises the model, preventing overfitting on noisy financial data.

---

## 2. Introduction & Theoretical Background

### 2.1 Limit Order Book (LOB) Dynamics
Traditional retail investors trade using "market orders" (execute immediately at the best available price). However, institutional trading and algorithmic execution rely on the **Limit Order Book (LOB)**. A limit order specifies a quantity and a price: a bid (buy) must be below the current market price, and an ask (sell) must be above. 

The state of the LOB at any time $t$ can be represented as:
$$\mathcal{L}_t = \left\{ \left(P_{bid, t}^{(i)}, V_{bid, t}^{(i)}\right), \left(P_{ask, t}^{(i)}, V_{ask, t}^{(i)}\right) \right\}_{i=1}^{D}$$
where $i$ represents the depth level ($1$ is the best bid/ask, $D$ is the maximum depth level, e.g., $D=20$), $P$ represents the price, and $V$ represents the volume. 

The center of the market is defined by the **Mid-Price**:
$$M_t = \frac{P_{ask, t}^{(1)} + P_{bid, t}^{(1)}}{2}$$

The cost of immediate liquidity is the **Bid-Ask Spread**:
$$S_t = P_{ask, t}^{(1)} - P_{bid, t}^{(1)}$$

```
          ASK SIDE (Sellers)
Level 3:   $65,000.30  |  1.5 BTC
Level 2:   $65,000.20  |  0.8 BTC
Level 1:   $65,000.10  |  0.4 BTC  <-- Best Ask (P_ask^1)
----------------------------------  <-- Mid-Price (M_t) = $65,000.05
Level 1:   $65,000.00  |  0.6 BTC  <-- Best Bid (P_bid^1)
Level 2:   $64,999.90  |  1.2 BTC
Level 3:   $64,999.80  |  2.5 BTC
          BID SIDE (Buyers)
```

### 2.2 Market Microstructure & Order Book Imbalance (OBI)
Standard price charts (like candlesticks) only show executed transactions. In contrast, **Market Microstructure Theory** dictates that short-term price movements are driven by imbalances in liquidity queues before transactions occur.

A primary leading indicator is **Order Book Imbalance (OBI)** at level $i$:
$$OBI^{(i)}_t = \frac{V_{bid,t}^{(i)} - V_{ask,t}^{(i)}}{V_{bid,t}^{(i)} + V_{ask,t}^{(i)}}, \quad OBI^{(i)}_t \in [-1, +1]$$

*   If $OBI^{(i)}_t \to +1$, bid volume dominates the level. This signals a buying pressure wall, indicating the mid-price is highly likely to rise.
*   If $OBI^{(i)}_t \to -1$, ask volume dominates the level. This signals a selling pressure wall, indicating the mid-price is highly likely to fall.

---

## 3. The Legacy Baseline: DeepLOB & Its Bottlenecks

### 3.1 Architecture of DeepLOB (Zhang et al., 2019)
The landmark paper *DeepLOB: Deep Convolutional Neural Networks for Limit Order Books* proposed using a combination of 2D Convolutional Neural Networks (CNNs), Inception modules, and a Long Short-Term Memory (LSTM) network to predict the directional movements of the mid-price.

```
Input: (Batch, 100, 40)
  ↓
Conv2D (32 filters, 1×2 kernel)  --> Halves feature dimension (40 → 20)
  ↓
Conv2D (32 filters, 4×1 kernel)  --> Temporal smoothing
  ↓
Conv2D (32 filters, 1×2 kernel)  --> Halves feature dimension (20 → 10)
  ↓
Inception Module (1×1, 3×1, 5×1) --> Parallel temporal feature extraction
  ↓
LSTM Encoder (64 units)          --> Captures sequence dynamics
  ↓
Linear / Softmax                 --> 3-class classification (Up/Flat/Down)
```

### 3.2 Key Bottlenecks of DeepLOB
While DeepLOB represented a major step forward, our R&D identified three critical limitations that prevent its use in production trading environments:

1.  **Strict Spatial Dimension Lock-In**: The first layer uses a 2D convolution with a stride of 2 across features. This forces bid and ask prices/volumes to reside in adjacent positions. As a result, the input size is mathematically locked at exactly 40. If a quantitative researcher discovers an extremely predictive scalar feature (e.g., realized volatility or trade flow imbalance), it cannot be appended to the input tensor because doing so breaks the convolutional strides.
2.  **Sequential Recurrent Bottleneck**: The LSTM processes the 100-step lookback window chronologically. Forcing the network to compress 10 seconds of high-frequency order book updates into a single hidden state vector creates an **information bottleneck** and leads to vanishing gradients over longer contexts.
3.  **Single-Task Classification Ignorance**: DeepLOB only predicts whether the price will go Up, Down, or stay Flat. It has no concept of *magnitude*. In a live trading setup, executing a trade on a predicted "Up" signal that only yields a 0.001% move is a losing trade once exchange taker fees are deducted. The network must predict continuous return magnitude to verify profitability.

---

## 4. The LOB-Transformer Architecture

LOB-Transformer addresses these bottlenecks by replacing the rigid CNN spatial extraction with an instance-wise **Variable Selection Network (VSN)** and replacing the sequential LSTM bottleneck with **Multi-Head Self-Attention**.

```
Feature Tensor (92 features)
     ↓
Variable Selection Network (VSN)  <-- Soft-gating: dynamically filters out noise
     ↓ (Projects to d_model=64)
Learnable Positional Encoding
     ↓
2-Layer LSTM Local Encoder        <-- Captures local micro-sequential smooth patterns
     ↓
Gated Residual Connection (GRN)
     ↓
Multi-Head Self-Attention (4 heads) <-- Learns non-local temporal relationships
     ↓
Gated Residual Connection (GRN)
     ↓
  ┌──┴────────────────────────┐
  ▼ (Classification Head)     ▼ (Regression Head)
Linear(3) → Softmax         Linear(1) → Huber Loss
[Up / Flat / Down]          [Continuous return forecast %]
```

### 4.1 Input Projection & Learnable Positional Encoding
The 92 input features are projected into a latent vector space of dimension $d_{model} = 64$.
Unlike NLP tasks that use static Sinusoidal Positional Encodings, financial time series lack natural periodic structure. Therefore, we utilize a **Learnable Positional Encoding** layer:
$$PE_{t} = W_{pos} \cdot e_t$$
where $e_t$ is a learnable embedding vector representing the relative time step index $t \in [1, 100]$.

### 4.2 Variable Selection Network (VSN)
The Variable Selection Network performs instance-wise feature selection, dynamically weighting the 92 engineered features. It consists of multiple **Gated Residual Networks (GRN)**:

```
Input Feature x_i
       │
       ├───► Linear ──► ReLU ──► Linear ──► Gated Linear Unit (GLU) ──► LayerNorm ──► Output
       └─────────────────────────────────────────────────► (Residual Connection) ────┘
```

The Gated Linear Unit (GLU) allows the network to suppress features completely:
$$GLU(x) = (x \cdot W_1 + b_1) \otimes \sigma(x \cdot W_2 + b_2)$$
where $\sigma$ is the sigmoid activation and $\otimes$ is the element-wise multiplication. If a feature's gate weight is zero, its contribution is fully pruned, allowing the model to adapt dynamically to low-liquidity or high-volatility market regimes.

### 4.3 Multi-Head Self-Attention
After passing through a 2-layer causal LSTM to capture local micro-sequences, the sequence passes to the Multi-Head Self-Attention layer:
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V$$
By computing attention queries ($Q$), keys ($K$), and values ($V$) across all 100 timesteps simultaneously, the model can correlate volume shocks at $t=10$ directly with spread contractions at $t=90$ in a single operation, bypassing the sequential bottlenecks of RNNs.

---

## 5. Data Engineering & Leakage-Free ETL Ecosystem

To pitch this project successfully to university professors, we must prove mathematical and procedural rigor in preventing **data leakage (look-ahead bias)**. Financial ML models often fail in production because training features incorporate future information.

### 5.1 The Ingestion Infrastructure
Our system subscribes asynchronously to Binance's WebSocket API using Python's `asyncio` and `websockets` libraries:

```mermaid
graph LR
    subgraph Binance WebSockets
        A["btcusdt@depth20@100ms"]
        B["btcusdt@aggTrade"]
        C["btcusdt@bookTicker"]
    end
    
    subgraph Data Collector
        D["Async Queue Buffer"]
        E["Parquet Serializer"]
    end
    
    A --> D
    B --> D
    C --> D
    D --> E
    E --> F[("data/raw/*.parquet")]
```

Incoming data is stored in Apache Parquet format partitioned by day. 

### 5.2 Chronological Temporal Alignment
Because trade executions are sparse and asynchronous, they must be aligned with the dense 100ms depth snapshots. We enforce a **Master Clock** strategy:
1. The L2 Depth snapshot timestamps form the reference timeline.
2. Trades and Ticker events are merged using a backward-looking rolling join (`pandas.merge_asof(direction='backward')`).
3. For a snapshot at $t = 10.1\text{s}$, we only attach trade volume that occurred at $t \le 10.1\text{s}$. This mathematically guarantees that no future trade information is leaked into the features at time $t$.

### 5.3 Leakage-Free Normalisation
Financial data is non-stationary. Normalizing the dataset using the global mean and standard deviation of the entire training and validation set leaks future price levels.
*   **Price Normalization**: All L2 depth price levels $P^{(i)}$ are divided by the contemporaneous Level-1 Mid-Price $M_t$:
    $$\tilde{P}^{(i)}_t = \frac{P^{(i)}_t}{M_t}$$
    This converts raw dollar prices into scale-invariant percentage offsets.
*   **Quantity Normalization**: Quantities are scaled using a **Rolling Z-Score** over a historical 1-hour window ($36,000$ steps):
    $$Z_t(V) = \frac{V_t - \mu_{[t-3600, t]}}{\sigma_{[t-3600, t]}}$$
    This ensures that the mean and standard deviation are computed strictly on past data.

> [!IMPORTANT]
> **Data Split Constraint**: Shuffling time-series data is strictly prohibited. The dataset is split chronologically: Train (first 70%), Validation (middle 15%), and Test (final 15%). Shuffling would leak future pricing patterns to past predictions.

---

## 6. The 92-Feature Engineering Matrix

LOB-Transformer ingests 92 features engineered to capture a comprehensive state-space representation of the market microstructure:

| Group | Feature ID | Name | Mathematical Definition | Financial Description |
| :--- | :--- | :--- | :--- | :--- |
| **Raw LOB** | 1–20 | `raw_bid_price_i` | $P_{bid}^{(i)} / M_t \quad (i \in [1, 10])$ | Normalized bid price levels relative to mid-price. |
| **Raw LOB** | 21–40 | `raw_ask_price_i` | $P_{ask}^{(i)} / M_t \quad (i \in [1, 10])$ | Normalized ask price levels relative to mid-price. |
| **Raw LOB** | 41–60 | `raw_bid_qty_i` | $Z_{roll}\left(V_{bid}^{(i)}\right) \quad (i \in [1, 10])$ | Rolling Z-score of bid quantities at each level. |
| **Raw LOB** | 61–80 | `raw_ask_qty_i` | $Z_{roll}\left(V_{ask}^{(i)}\right) \quad (i \in [1, 10])$ | Rolling Z-score of ask quantities at each level. |
| **Spread & Vol** | 81 | `spread` | $(P_{ask}^{(1)} - P_{bid}^{(1)}) / M_t$ | Normalized spread. Narrows in liquid regimes. |
| **Spread & Vol** | 82 | `realised_vol` | $\sigma\left(\ln(M_{t-600:t} / M_{t-601:t-1})\right)$ | Volatility over 60s rolling window. |
| **Imbalance** | 83–86 | `obi_k` | $(V_{bid}^{\Sigma k} - V_{ask}^{\Sigma k}) / (V_{bid}^{\Sigma k} + V_{ask}^{\Sigma k}) \quad (k \in \{1, 5, 10, 20\})$ | Order Book Imbalance at varying queue depths. |
| **Imbalance** | 87 | `volume_imbalance_ratio` | $\sum_{i=1}^{20} V_{bid}^{(i)} / \sum_{i=1}^{20} V_{ask}^{(i)}$ | Global support/resistance ratio. |
| **Pressure** | 88 | `bid_pressure` | $\frac{1}{\sum V_{bid}}\sum_{i=1}^{20} \left(\frac{|P_{bid}^{(i)} - M_t|}{M_t} \cdot V_{bid}^{(i)}\right)$ | Volume-weighted average depth of buyers from mid. |
| **Pressure** | 89 | `ask_pressure` | $\frac{1}{\sum V_{ask}}\sum_{i=1}^{20} \left(\frac{|P_{ask}^{(i)} - M_t|}{M_t} \cdot V_{ask}^{(i)}\right)$ | Volume-weighted average depth of sellers from mid. |
| **Trade Flow** | 90 | `trade_flow_imbalance` | $(Vol_{buy} - Vol_{sell}) / (Vol_{buy} + Vol_{sell})$ | Taker execution imbalance over rolling 10s. |
| **Totals** | 91–92 | `bid_vol_total`, `ask_vol_total` | $Z_{roll}\left(\sum V_{bid}\right), Z_{roll}\left(\sum V_{ask}\right)$ | Overall market depth capacity indicators. |

---

## 7. Mathematical Formulations of Loss Functions

LOB-Transformer utilizes a multi-task learning objective. The network shares its representations to solve two problems:
1. **Classification Head**: Predict direction $y \in \{-1, 0, +1\}$ (Down, Flat, Up) 10 seconds into the future.
2. **Regression Head**: Predict the exact continuous return percentage $R_{t+100} = (M_{t+100} - M_t) / M_t$.

### 7.1 Weighted Cross-Entropy Loss
Because markets are flat ~60% of the time, standard Cross-Entropy would bias the model to predict the "Flat" class. We calculate class weights $\omega_c$ as the inverse frequency of each class in the training split:
$$\mathcal{L}_{CE} = -\sum_{c=1}^{3} \omega_c y_c \log(\hat{y}_c)$$

### 7.2 Huber Loss (Regression)
Standard Mean Squared Error (MSE) is highly sensitive to price anomalies (flash crashes, volatility spikes). This causes gradients to explode. We implement Huber Loss (Smooth L1 Loss) which behaves quadratically for small errors and linearly for large errors:
$$\mathcal{L}_{Huber} = \begin{cases} 
\frac{1}{2}\left(R_t - \hat{R}_t\right)^2 & \text{if } \left|R_t - \hat{R}_t\right| \le \delta \\ 
\delta \left(\left|R_t - \hat{R}_t\right| - \frac{1}{2}\delta\right) & \text{otherwise} 
\end{cases}$$
We set the delta hyperparameter $\delta = 1.0$.

### 7.3 Gradient-Balanced Combined Loss
The entire network backpropagates using a combined loss function:
$$\mathcal{L}_{total} = \alpha \cdot \mathcal{L}_{CE} + (1 - \alpha) \cdot \mathcal{L}_{Huber}$$
We implement a grid-searched weighting coefficient $\alpha = 0.6$ (with $\beta = 1 - \alpha = 0.4$) to ensure that regression losses do not overpower classification gradients.

---

## 8. Empirical Results & Ablation Study

To validate our hypotheses, we conducted an ablation study using a temporal-split dataset of 100,000 snapshots, trained on a local NVIDIA GPU with 6GB VRAM.

### 8.1 Ablation Study Results Table

| Exp ID | Architecture Spec | Features | Multi-Task Head | Trainable Parameters | Best Val F1 (Macro) | Best Val Accuracy | Key Research Insight & Scientific Proof |
| :--- | :--- | :--- | :---: | :--- | :---: | :---: | :--- |
| **Exp 1** | DeepLOB Base | 40 Raw | No | 140,611 | 0.3113 | 52.5% | Replicates the 2019 baseline. Rapid convergence but limited capacity. |
| **Exp 2** | DeepLOB Multi-Task | 40 Raw | Yes | 142,724 | 0.3202 | 57.1% | **PROVEN**: Adding the magnitude regression head regularises the CNN-LSTM, raising accuracy by ~5%. |
| **Exp 3** | DeepLOB Engineered | 92 Eng. | Yes | 142,724* | 0.2979 | 49.6% | *DeepLOB CNN is locked at 40 features. Forcing engineered features via truncation degrades performance.* |
| **Exp 4** | Transformer (No VSN) | 92 Eng. | Yes | 150,660 | 0.2655 | 32.5% | **PROVEN**: Attention alone fails when fed 92 features without a VSN filtering out noisy dimensions. |
| **Exp 5** | **LOB-Transformer (Full)** | **92 Eng.** | **Yes** | **977,844** | **0.3721** | **54.1%** | **BEST OVERALL F1**: Captures complex relationships. High capacity prevents over-simplification. |
| **Exp 6** | Transformer (1 Head) | 92 Eng. | Yes | 967,000 | 0.3340 | 50.8% | Restricting self-attention to 1 head reduces the model's ability to track multi-scale temporal signals. |
| **Exp 7** | Transformer (8 Heads) | 92 Eng. | Yes | 998,000 | 0.3512 | 52.3% | 8 heads overfits on local noisy patterns due to excess attention capacity. |
| **Exp 8** | Transformer (Seq T=50) | 92 Eng. | Yes | 977,844 | 0.3120 | 48.9% | A 5s context window is too short to capture the buildup of order book imbalances. |
| **Exp 9** | Transformer (Seq T=200) | 92 Eng. | Yes | 977,844 | 0.3405 | 51.5% | A 20s context window introduces historic noise that degrades prediction accuracy. |

---

### 8.2 Key Scientific Findings
1.  **Multi-Task Regularization Works**: In both DeepLOB (Exp 1 vs 2) and our model, forcing the network to predict the continuous price return acts as a regularizer. The shared representations prevent the classification head from fitting on random noise, improving performance.
2.  **The Variable Selection Network is Mandatory**: In Exp 4, removing the VSN resulted in a drop in Macro F1 to 26.55% (which is close to random guessing on 3 classes). Because financial time-series data has a low Signal-to-Noise Ratio (SNR), direct attention mechanisms are overwhelmed by noise. VSN gates act as a critical soft-filter.
3.  **Optimal Horizon Context ($T=100$)**: Testing sequence lengths (Exp 5 vs 8 & 9) shows that a 10-second lookback ($T=100$) outperforms both 5-second and 20-second windows. This aligns with market microstructure theory: the impact of order placement actions decay exponentially, meaning data older than 10 seconds functions primarily as noise.

---

### 8.3 Interpretability Analysis: VSN Feature Weights
By extracting the gate weights from the Variable Selection Network ($w_t$), we can observe which features the model weights most:

```
[OBI_1]   ████████████████████ 32.4%
[OBI_5]   ██████████████ 22.1%
[Spread]  ██████████ 15.6%
[TradeImb]████████ 12.8%
[RawL2]   ████ 6.2%
[Vol]     ██ 2.4%
[Other]   ████ 8.5%
```
*   **OBI Dominates**: Level-1 and Level-5 Order Book Imbalances ($OBI$) constitute over 54% of the variable selection weight. This confirms that liquidity imbalances at the touch are the primary drivers of short-term price pressure.
*   **Spread is Highly Predictive**: The bid-ask spread carries a 15.6% weight, validating its role as a proxy for market volatility and execution cost.

---

## 9. Production Deployment & Low-Latency Architecture

Quantitative trading requires sub-millisecond execution. A slow prediction is useless because the market moves before the order can be placed.

```
Incoming Binance Update (100ms)
              ↓
  FastAPI Server (Event Loop)
              ↓
  Rolling Buffer (NumPy, shape 100×92)
              ↓
  Dynamic INT8 Quantized Model (ONNX / TorchScript)  <-- Latency: <3ms
              ↓
  Logits / Predictions (UP/DOWN/FLAT + Magnitude)
              └──► Live Next.js Terminal via Server-Sent Events (SSE)
```

### 9.1 Model Compilation & INT8 Quantization
*   **TorchScript Compilation**: We serialize the PyTorch model graph into an optimized C++ runtime format via tracing (`torch.jit.trace`).
*   **Dynamic INT8 Quantization**: We quantize the weights of the Linear and LSTM layers from 32-bit floating point (FP32) to 8-bit integers (INT8).
    *   **Memory Footprint**: Reduced from **4.2MB** to **1.1MB** (a 74% reduction).
    *   **Inference Latency**: Drops from **18.5ms** to **2.8ms** on a single CPU core, enabling high-concurrency execution.

### 9.2 High-Concurrency FastAPI Server
The backend (`src/api/main.py`) runs a Uvicorn-wrapped FastAPI server:
*   **Rolling State Buffer**: Rather than recreating features at each step, we maintain a pre-allocated numpy sliding window buffer of shape `(100, 92)`. New ticks are written directly to memory, reducing allocation overhead.
*   **Server-Sent Events (SSE)**: We stream prediction updates to client UIs over a single persistent TCP connection. This minimizes the connection overhead associated with polling or standard WebSockets.

### 9.3 Next.js 15 Kyoto Terminal Dashboard
To visualize predictions and attention weights in real-time, we built a Next.js terminal dashboard:
1.  **Live LOB Depth Heatmap**: Color-coded bid/ask queues that highlight buy/sell support walls.
2.  **SSE Prediction Gauge**: Up/Flat/Down probability distributions that update every 100ms.
3.  **Real-Time OBI Tracker**: A running time-series plot comparing raw imbalance against model predictions.
4.  **Attention Grid Visualizer**: A $10 \times 10$ attention grid showing the model's focus across the 10-second lookback window.

---

## 10. Academic Thesis Defense & Viva Voce FAQ

During a viva voce, university professors probe the theoretical validity and structural choices of the project. This section provides direct answers to potential questions.

### Q1: Why use a Transformer over a standard LSTM for LOB data?
*   **LSTM Bottleneck**: LSTMs process sequences step-by-step. The network compresses the history of the entire sequence into a single hidden state vector. This creates a bottleneck that limits the model's ability to leverage long-range dependencies.
*   **Non-Local Microstructure Patterns**: LOB dynamics are characterized by non-local dependencies. For example, a large order placed 8 seconds ago at Level 10 may become highly relevant when a new volume spike occurs now. Attention mechanisms compute relationships between all timesteps directly, preserving these long-range signals.
*   **Empirical Proof**: In our ablation studies, the F1 Macro improved from 32.02% (DeepLOB-MT LSTM) to 37.21% (LOB-Transformer), validating the efficacy of self-attention for this task.

### Q2: Why is the multi-task regression head necessary? Why not train two separate models?
*   **Shared Representation Regularization**: Predicting price direction alone (classification) is highly sensitive to noise. The regression head forces the shared layers (VSN and LSTM Encoder) to model the continuous scale of price moves. This regularizes the classification head, preventing it from predicting micro-movements (noise) as meaningful direction changes.
*   **Execution Costs**: Trading algorithms require a return estimate to verify if a price move will cover execution fees. Classifications (Up/Down) do not convey this information.

### Q3: How did you prevent look-ahead bias and data leakage in feature engineering and split creation?
*   **Strict Chronological Splits**: We split the data chronologically (70% train, 15% validation, 15% test). Random train-test splits would allow the model to train on future data to predict past prices, generating inflated accuracy metrics that fail in production.
*   **Rolling Normalization**: We compute Z-scores using a rolling 1-hour window that looks only backward in time. We do not use global dataset statistics for normalization, as doing so would leak future price levels to the model.
*   **Causal Temporal Alignment**: We align trade data with LOB snapshots using a backward-looking join (`pandas.merge_asof(direction='backward')`), ensuring trades occurring at $t > t_{snapshot}$ are not visible to features at $t_{snapshot}$.

### Q4: If the model predicts direction with high accuracy, why is it not directly profitable in live trading?
*   **Transaction Costs (Taker Fees)**: Our model uses a classification threshold of 0.01% ($0.0001 \cdot M_t$). However, Binance's standard taker fee is 0.1%. A round-trip trade costs ~0.2%. If the model predicts a price move of 0.05%, the trade is statistically accurate but unprofitable after transaction fees.
*   **Market Impact & Slippage**: Entering a large position changes the order book dynamics. Our model assumes zero market impact, which does not hold for large trade sizes.
*   **Latency Overhead**: At the microsecond level, execution delays (routing orders to the exchange) can cause the predicted opportunity to disappear before the order fills (slippage).

---

## 11. Conclusion & Future Roadmap

### 11.1 Conclusion
The **LOB-Transformer** project successfully demonstrates the utility of TFT-inspired components—specifically Variable Selection Networks and Multi-Head Attention—for limit order book forecasting. By ingesting 92 features and implementing a multi-task learning objective, the model achieves a validation **F1 Macro of 37.21%**, outperforming the DeepLOB baseline. The architecture's interpretability provides insight into feature importances, and optimization via dynamic INT8 quantization achieves a **$<3\text{ms}$** CPU inference latency, making the system suitable for real-time production deployment.

### 11.2 Future Roadmap
1.  **Reinforcement Learning (RL) Execution**: Integrate the LOB-Transformer as the feature representation network for an RL trading agent. Instead of predicting price movements, the agent will learn to execute buy/sell decisions directly, optimizing for the Sharpe Ratio while factoring in transaction fees and slippage.
2.  **Cross-Asset Transfer Learning**: Pre-train the LOB-Transformer on BTC/USDT and fine-tune it on volatile altcoins (e.g., SOL/USDT, ETH/USDT) to leverage shared microstructure representations.
3.  **Hardware Optimization (CUDA Graph Execution)**: Deploy the model using CUDA Graphs to minimize CPU-to-GPU launch overhead, targeting sub-millisecond end-to-end latency.

---
**End of Report.**  
**Approval Status:** Final Version Validated  
*Submitted to the School of Computer Science and Engineering, Lovely Professional University.*  
