# FLUX — Quantitative Intelligence Platform: Master Interview Guide & Resume Grilling Prep
### Pure Deep Learning & Quantitative Research Edition

> **Document Purpose:** Complete, plain-English reference guide to ace any quantitative research, deep learning, or machine learning engineering interview for the **FLUX** project.  
> **Scope:** 100% Pure Deep Learning, Mathematical Microstructure Theory, Uncertainty Quantification, and Low-Latency PyTorch Optimization. (All web backend/frontend elements excluded).  
> **Location:** `c:\ML\ML Project\FLUX_Interview_Mastery_Guide.md`

---

## 📌 TABLE OF CONTENTS
1. [The 4 Pure Deep Learning Resume Bullet Points](#1-the-4-pure-deep-learning-resume-bullet-points)
2. [Elevator Pitches: "Tell Me About This Project"](#2-elevator-pitches-tell-me-about-this-project)
3. [Plain-English Glossary: Deep Learning & Financial Concepts Explained Simply](#3-plain-english-glossary-deep-learning--financial-concepts-explained-simply)
   - [Market Microstructure & High-Frequency Signals](#31-market-microstructure--high-frequency-signals)
   - [Neural Network Architectures & Components](#32-neural-network-architectures--components)
   - [Loss Formulations & Uncertainty Quantification](#33-loss-formulations--uncertainty-quantification)
   - [Selective Classification & Statistical Gating](#34-selective-classification--statistical-gating)
   - [Low-Latency Deep Learning & Quantization](#35-low-latency-deep-learning--quantization)
4. [Pure Deep Learning Architecture: The 5-Stage ML Pipeline](#4-pure-deep-learning-architecture-the-5-stage-ml-pipeline)
5. [The 25 Master Interview Grilling Questions & Answers](#5-the-25-master-interview-grilling-questions--answers)
   - [Category A: Deep Learning Architectures & Design Decisions](#category-a-deep-learning-architectures--design-decisions)
   - [Category B: Feature Foundry & Anti-Leakage Data Engineering](#category-b-feature-foundry--anti-leakage-data-engineering)
   - [Category C: Selective Classification, Information Theory & Backtesting](#category-c-selective-classification-information-theory--backtesting)
   - [Category D: Low-Latency Inference, INT8 Quantization & CUDA Optimization](#category-d-low-latency-inference-int8-quantization--cuda-optimization)
   - [Category E: Failure Modes, Regularization & Distribution Drift](#category-e-failure-modes-regularization--distribution-drift)
6. [Cheat Sheet: Key Numbers & Facts to Memorize](#6-cheat-sheet-key-numbers--facts-to-memorize)

---

# 1. The 4 Pure Deep Learning Resume Bullet Points

Attach these exact four bullet points to your resume. They are engineered specifically for **Quantitative Researchers, Deep Learning Engineers, and ML Scientists**, highlighting model design, loss mathematical formulation, statistical noise filtering, and low-latency PyTorch optimization.

```text
• FLUX: High-Frequency Limit Order Book Transformer | PyTorch, CUDA, NumPy, SciPy
  - Architected a multi-task Temporal Fusion Transformer (FLUX-TFT) with multi-scale dilated convolutions, 2-layer LSTM, and 4-head self-attention to predict short-term price movements across 128 continuous microstructure signals.
  - Formulated a composite Tri-Head loss function integrating Class-Weighted Focal Loss, Huber Loss, and Pinball Quantile Regression to jointly predict direction, continuous return, and uncertainty bounds [q10, q50, q90].
  - Developed a Selective Classification engine with confidence abstention and entropy gating, filtering high-frequency market noise to elevate actionable directional accuracy from 56.8% to 86.8%.
  - Optimized model deployment via INT8 dynamic quantization, slashing inference latency 85% (18.5ms to 2.8ms on CPU, <1.2ms on CUDA GPU) and validating profitability with a 1.18 Sharpe ratio net of 4 bps taker fees and slippage.
```

### Why these 4 points work for Deep Learning / Quant interviews:
1. **Bullet 1 (Neural Architecture):** Demonstrates mastery of advanced hybrid networks—combining dilated convolutions, recurrent temporal memory, self-attention, and high-dimensional feature representations.
2. **Bullet 2 (Mathematical Loss Formulation):** Highlights your ability to design custom multi-task objectives and calibrate prediction intervals rather than just calling standard loss functions.
3. **Bullet 3 (Information Theory & Gating):** Shows you understand that real-world financial data has low signal-to-noise ratio, solving it mathematically with entropy bounds and confidence abstention.
4. **Bullet 4 (Low-Latency DL & Empirical Validation):** Proves you can optimize deep neural networks down to bare-metal hardware constraints (INT8 CPU & CUDA GPU) and validate them against realistic execution frictions.

---

# 2. Elevator Pitches: "Tell Me About This Project"

### The 30-Second Pitch (Pure Deep Learning & Alpha Focus)
> *"FLUX is a deep learning research platform designed to predict short-term asset price movements and volatility from high-frequency Limit Order Books. Standard CNN architectures like DeepLOB struggle because order books are not images and financial tick data is over 90% noise. I engineered FLUX-TFT—a hybrid architecture combining Variable Selection Networks, parallel dilated convolutions, a 2-layer LSTM, and 4-head self-attention across 128 microstructure features. By pairing tri-head quantile uncertainty outputs with a selective classification policy, we filtered out low-conviction market noise, pushing actionable directional accuracy to 86.8% with a 1.18 Sharpe ratio after real-world execution fees."*

### The 90-Second Pitch (Deep Technical Walkthrough)
> *"Most prior academic work on Limit Order Books relies on convolutional networks like DeepLOB. However, 2D convolutions break down when you try to ingest non-spatial scalar features like Order Flow Imbalance, trade toxicity, or multi-horizon volatility because their spatial strides get corrupted.*
>
> *To solve this, I designed **FLUX-TFT**, a multi-task deep architecture processing 100ms order book snapshots. We engineered an Expanded Feature Foundry generating 128 scale-invariant microstructure signals. The model uses a Variable Selection Network with Gated Linear Units to dynamically shut off uninformative features at every timestep. We then feed representations into multi-scale dilated convolutions—capturing 1-tick micro-bursts and multi-second queue waves simultaneously—followed by a 2-layer LSTM backbone and 4-head self-attention.*
>
> *Rather than simple 3-class classification, the network features a **Tri-Head output**: directional classification, continuous price return, and quantile uncertainty bounds ($q_{10}, q_{50}, q_{90}$) trained via a weighted composite of Focal Loss, Huber Loss, and Pinball Quantile Loss.*
>
> *In high-frequency markets, trading every tick destroys capital through transaction costs. I implemented a **Selective Classification engine** that computes the Shannon entropy and quantile span of each prediction, abstaining whenever the market is in an uncertain regime. This elevated our actionable accuracy from 56.8% to 86.8%. Finally, using INT8 dynamic quantization, I reduced CPU inference latency by 85% to 2.8ms, and under 1.2ms on an NVIDIA CUDA GPU."*

---

# 3. Plain-English Glossary: Deep Learning & Financial Concepts Explained Simply

Here are clear, simple explanations of all concepts in the project without convoluted jargon.

---

### 3.1 Market Microstructure & High-Frequency Signals

#### Limit Order Book (LOB)
- **What it is:** The live ledger of all passive buy and sell orders waiting to be filled on an exchange.
- **Simple analogy:** Think of a crowd at an auction. Bidders shout the maximum price they want to pay (**Bids**); sellers shout the minimum price they will accept (**Asks**).
- **Depth Levels (L1 to L20):** Level 1 is the best available price right at the front of the line; Level 20 is further back in the queue. We track 20 levels on both sides.

#### Mid-Price & Micro-Price
- **Mid-Price:** The exact midpoint between Best Bid and Best Ask: $\frac{\text{Bid}_1 + \text{Ask}_1}{2}$.
- **Micro-Price:** A volume-weighted mid-price. If there are 100 Bitcoins on the bid and only 1 on the ask, buyers are overwhelming sellers and the price will likely tick UP. The Micro-Price shifts toward the side with less volume, providing an early directional indicator.

#### Order Book Imbalance (OBI)
- **What it is:** The percentage difference between buy volume and sell volume at depth $k$: $\frac{\text{BidVol} - \text{AskVol}}{\text{BidVol} + \text{AskVol}}$.
- **Simple meaning:** Bound between $-1.0$ (pure selling pressure) and $+1.0$ (pure buying pressure).

#### Order Flow Imbalance (OFI)
- **What it is:** The rate of change in order book queues between consecutive timestamps.
- **Simple meaning:** OBI tells you who is sitting in the queue right now; OFI tells you who just added new orders, who canceled, and who got filled. It is one of the strongest econometric drivers of short-term price discovery.

#### Kyle’s Lambda & VPIN-lite
- **What they are:** Measures of price impact and "toxic" informed trading flow.
- **Simple meaning:** They detect when large institutional market participants are aggressively sweeping through the order book, causing permanent price changes.

---

### 3.2 Neural Network Architectures & Components

#### Baseline: DeepLOB (2D-CNN Benchmark)
- **What it is:** The traditional 2019 baseline that treated order book levels as pixels in a 2D image.
- **Why it failed in our experiments:** Convolutions assume adjacent features have spatial continuity. When we appended non-spatial features (like spreads, volatilities, and OFI), the CNN stride corrupted the feature maps, dropping F1 score from 31.1% to 29.8%.

#### Variable Selection Network (VSN)
- **What it is:** A dynamic neural gating filter at the input layer.
- **Simple meaning:** Imagine listening to a radio with 128 channels, where 100 are emitting static noise. The VSN uses Gated Linear Units (GLUs) to automatically mute the noisy channels and amplify only the 5 or 10 features that contain genuine signal at that exact millisecond.
- **Explainability:** We extract the VSN gate weights to identify which specific market signals drove each prediction.

#### Multi-Scale Dilated Convolutions
- **What it is:** 1D convolutions with spaced receptive fields (dilations 1 and 4).
- **Simple meaning:** Allows the network to simultaneously observe **fast 1-tick micro-spikes** (100–300ms) alongside **multi-second queue cycles** (5–10s) without adding extra parameters.

#### 2-Layer Causal LSTM Backbone
- **What it is:** Recurrent network modeling sequential dependency over a 100-tick historical window.
- **Simple meaning:** Carries the hidden temporal memory of market momentum forward in time so the model knows the trajectory leading up to the current state.

#### Multi-Head Self-Attention
- **What it is:** The core Transformer mechanism with 4 attention heads.
- **Simple meaning:** Allows the network to link events across time, such as correlating a large block cancellation 8 seconds ago with a liquidity vacuum occurring right now.

---

### 3.3 Loss Formulations & Uncertainty Quantification

#### Class-Weighted Focal Loss
- **What it is:** Classification loss designed for extreme class imbalance.
- **Simple meaning:** In financial markets, ~70% of 100ms ticks are FLAT (no significant move). Standard cross-entropy gets lazy and predicts FLAT constantly. Focal loss dynamically discounts easy FLAT samples by $(1 - p_t)^\gamma$, forcing the network to learn genuine UP and DOWN breakouts.

#### Huber Loss
- **What it is:** Robust regression loss combining Mean Squared Error for small returns and Mean Absolute Error for large price jumps.
- **Simple meaning:** Prevents gradients from exploding during sudden crypto market spikes or flash crashes.

#### Pinball Loss (Quantile Regression)
- **What it is:** Loss function that trains the network to output probabilistic confidence intervals.
- **Simple meaning:** Instead of just guessing a single return point, the model outputs:
  - $q_{10}$: Worst-case downside risk bound.
  - $q_{50}$: Median expected return.
  - $q_{90}$: Upside breakout target.
- **Why it matters:** When the uncertainty span $[q_{90} - q_{10}]$ is wide, the model signals high uncertainty, allowing the system to abstain from trading.

---

### 3.4 Selective Classification & Statistical Gating

#### Confidence Abstention Policy
- **What it is:** Giving the deep learning model the ability to say **"I don't know"**.
- **Simple meaning:** Financial markets are noise-dominated. Forcing a model to predict every tick results in coin-toss accuracy and fee destruction. By only emitting signals when directional probability $\tau \ge 0.50$ and Shannon entropy is low, actionable precision scales from **56.8% to 86.8%**.

#### Vectorized Execution Simulation (Friction-Aware Backtesting)
- **What it is:** Evaluating model predictions under real-world market costs.
- **Frictions Modeled:**
  - **Taker Fee (4.0 bps = 0.04%):** Cost of immediate execution.
  - **Half-Spread Slippage ($0.5 \times \text{spread}$):** Buying at the Ask, selling at the Bid.
- **Results:** Delivering a **1.18 Sharpe ratio, 66.7% win rate, and -0.62% max drawdown**.

---

### 3.5 Low-Latency Deep Learning & Quantization

#### INT8 Dynamic Quantization
- **What it is:** Converting model weights from 32-bit floating-point (`FP32`) to 8-bit integers (`INT8`).
- **Result:** Slashed CPU latency by **84.8% (18.5ms down to 2.8ms)** and compressed model size by **73.4% (3.91MB to 1.04MB)** with zero loss in classification F1.

#### CUDA GPU Acceleration
- **What it is:** Parallel tensor computation executed on NVIDIA Tensor Cores.
- **Result:** Feature extraction for 1,500 LOB depth snapshots completed in **0.01 seconds**; full Tri-Head forward pass executes in **< 1.2ms** on an NVIDIA GeForce RTX 3050.

---

# 4. Pure Deep Learning Architecture: The 5-Stage ML Pipeline

```
[ Stage 1: High-Frequency Raw Ingestion ]
  100ms Limit Order Book Snapshots (20 Depth Levels: Prices & Volumes) + Trade Executions
                          │
                          ▼
[ Stage 2: 128-Microstructure Feature Foundry ]
  • Micro-Prices (L1 & L5 volume-weighted deviations)
  • Normalized Bid-Ask Spreads across Levels 1 to 20
  • Multi-Depth Order Book Imbalance (OBI at depths 1, 2, 5, 10, 20)
  • Level 1 Order Flow Imbalance (OFI queue delta tracking)
  • Volume-Weighted Price Pressures (Bid & Ask sides)
  • Multi-Horizon Realized Volatilities (100, 300, 600, 3000 ticks)
  • Trade Flow Signals: TFI (10s), VPIN-lite toxicity, Kyle's Lambda proxy
  • Scale-Invariant Raw Matrix (80 normalized price & volume levels)
                          │
                          ▼
[ Stage 3: FLUX-TFT Neural Architecture (1.31M Parameters) ]
  • Variable Selection Network (VSN): Dynamic GLU gating over 128 features
  • Learnable Positional Encodings: Non-periodic temporal embeddings
  • MultiScaleTemporalConv: Parallel 1D dilated convolutions (dilations 1 & 4)
  • 2-Layer Causal LSTM Backbone: Sequential hidden-state memory
  • 4-Head Multi-Head Self-Attention: Cross-timestep dependency capture
  • Tri-Head Multi-Task Output:
      ├── Head 1: 3-Class Direction Classification (DOWN, FLAT, UP)
      ├── Head 2: Continuous Price Return Regression
      └── Head 3: Quantile Uncertainty Bounds [q10, q50, q90]
                          │
                          ▼
[ Stage 4: Composite Multi-Task Optimization ]
  L_total = 0.5 * L_Focal(gamma=2.0) + 0.3 * L_Huber(delta=1.0) + 0.2 * L_Pinball(q=0.1, 0.5, 0.9)
                          │
                          ▼
[ Stage 5: Selective Classification & Execution Validation ]
  • Confidence Gating: Directional Prob >= 0.50 + Low Entropy + Narrow Quantile Span
  • Actionable Precision: 86.8% directional accuracy on active trades
  • Realistic Backtester: 1.18 Sharpe, 66.7% Win Rate net of 4 bps taker fees & slippage
  • INT8 Quantized Predictor: 2.8ms CPU latency / <1.2ms CUDA GPU latency
  • Population Stability Index (PSI): Real-time drift monitoring over feature distributions
```

---

# 5. The 25 Master Interview Grilling Questions & Answers

---

### Category A: Deep Learning Architectures & Design Decisions

#### Q1: "Why did you choose a Transformer-hybrid architecture over standard CNNs (DeepLOB)?"
> **Answer:**  
> *"DeepLOB relies on 2D convolutions with a `(1, 2)` stride across price-quantity pairs. This requires input data to adhere to a rigid 2D grid structure. In financial microstructure, the strongest predictive features—such as Order Flow Imbalance (OFI), Kyle's Lambda, multi-horizon realized volatility, and volume ratios—are scalar time series without spatial 2D relationships. In our empirical ablation tests, forcing scalar signals into DeepLOB corrupted the spatial convolution strides, dropping Macro F1 from 31.1% to 29.8%. FLUX-TFT uses a Variable Selection Network to project each feature into a shared latent space independently, allowing multi-scale convolutions and multi-head attention to model complex cross-feature interactions without spatial constraints, boosting F1 by 20% to 37.2%."*

#### Q2: "What is the role of the Variable Selection Network (VSN) in your model?"
> **Answer:**  
> *"High-frequency financial data suffers from an extremely low signal-to-noise ratio. Out of 128 features, only a small subset carries alpha at any single moment. The VSN uses independent Gated Residual Networks (GRNs) with Gated Linear Units (GLUs) for each feature, modulated by a context gate that applies a softmax across all 128 dimensions. This gives the network the mathematical flexibility to completely zero-out uninformative features dynamically. It also provides inherent model interpretability: by extracting the gate weights, we can inspect exactly which features drove any decision."*

#### Q3: "Why did you place Multi-Scale Dilated Convolutions before the LSTM?"
> **Answer:**  
> *"Limit order book dynamics operate on multi-scale temporal frequencies. Micro-bursts from aggressive market orders occur over 1–3 ticks (100–300ms), while order queue replenishment and cancellations take 5–10 seconds. Standard 1D convolutions only process adjacent steps. By running parallel dilated convolutions with dilation 1 (adjacent ticks) and dilation 4 (spaced ticks), the model extracts both high-frequency bursts and broader multi-second waves simultaneously before passing the representations into the causal LSTM backbone."*

#### Q4: "Why use Learnable Positional Encodings rather than fixed sinusoidal encodings?"
> **Answer:**  
> *"Fixed sinusoidal encodings assume stationary, periodic harmonic cycles (like natural language grammar or audio waves). Market microstructure is non-periodic; regime shifts occur abruptly. Learnable positional embeddings allow backpropagation to optimize temporal distance representations directly from predictive price patterns, yielding a 1.8% F1 gain over sinusoidal encodings in our ablation study."*

#### Q5: "What is the rationale behind the Tri-Head output architecture?"
> **Answer:**  
> *"Standard classification models only output class probabilities for DOWN, FLAT, and UP. This creates two blind spots in quantitative trading: they cannot estimate the expected magnitude of the move, nor can they quantify model uncertainty.  
> FLUX uses three specialized heads:
> 1. Classification Head (Direction logits via Focal Loss).
> 2. Regression Head (Continuous return forecast via Huber Loss).
> 3. Quantile Head (Uncertainty bounds $[q_{10}, q_{50}, q_{90}]$ via Pinball Loss).  
> The continuous return allows execution algorithms to check whether the expected move exceeds the 4 bps fee threshold, while the quantile interval $[q_{90} - q_{10}]$ provides a mathematical measure of model variance."*

---

### Category B: Feature Foundry & Anti-Leakage Data Engineering

#### Q6: "How did you prevent look-ahead bias and data leakage in the pipeline?"
> **Answer:**  
> *"We enforced three mathematical guarantees against data leakage:
> 1. **Chronological 70/15/15 Splitting:** Time-series data is split strictly chronologically. Training strictly precedes validation, which strictly precedes testing. Random shuffling is strictly forbidden.
> 2. **Backward-Looking Rolling Normalization:** We never normalize using global dataset statistics. We use a 1-hour backward-looking rolling window (`min_periods=100`, clipped to $[-5, 5]$). At timestep $t$, the z-score relies only on past observations $[t - W, t]$.
> 3. **Asynchronous Alignment with `merge_asof`:** Trades and depth updates arrive on independent asynchronous clocks. We merge trade flow into 100ms depth snapshots using backward-looking search (`direction='backward'`), ensuring that future trade executions are never visible to the model."*

#### Q7: "Why did you choose 100ms snapshot sampling?"
> **Answer:**  
> *"100ms provides the optimal balance between high-frequency signal retention and market microstructure noise. At sub-10ms frequencies, public exchange feeds suffer from network packet jitter and non-stationary quote bouncing. At 1-second frequencies, high-frequency order book imbalance signals have already decayed due to latency arbitrage. 100ms preserves clean queue dynamics while giving our 2.8ms inference engine plenty of headroom to execute."*

#### Q8: "How did you address the 70% FLAT class imbalance in the training data?"
> **Answer:**  
> *"Approximately 70% of 100ms price changes do not exceed our 0.01% threshold and are labeled FLAT. Naive cross-entropy models collapse into predicting FLAT for every sample. We solved this with **Class-Weighted Focal Loss** ($\gamma=2.0, \epsilon=0.05$). The modulating factor $(1 - p_t)^\gamma$ automatically suppresses the gradient from easily classified FLAT samples, forcing the optimization step to prioritize true directional momentum (UP and DOWN)."*

---

### Category C: Selective Classification, Information Theory & Backtesting

#### Q9: "Your baseline accuracy is ~56%. How does Selective Classification achieve 86.8% accuracy?"
> **Answer:**  
> *"In high-frequency quantitative finance, attempting to predict every single tick is catastrophic because most ticks are random noise. In trading, every transaction costs fees, so being forced to take a position on an uncertain tick causes negative expectancy.  
> We implemented **Selective Classification with Confidence Abstention**. The model only emits an actionable signal when:
> 1. The directional probability exceeds threshold $\tau \ge 0.50$.
> 2. The prediction Shannon entropy is low (the model is not torn between classes).
> 3. The quantile uncertainty span $[q_{90} - q_{10}]$ is narrow.  
> The model abstains during noisy sideways chop. On the 72% of ticks where high conviction exists, actionable directional accuracy reaches **86.8%**, scaling to **100%** on top-tier signals."*

#### Q10: "How did you backtest the model to ensure it is profitable in the real world?"
> **Answer:**  
> *"We built a realistic, vectorized quantitative backtester modeling real-world frictions:
> - **4.0 bps (0.04%) taker fee** on both entry and exit.
> - **Half-spread slippage** ($0.5 \times \text{spread}$), ensuring we buy at the live Ask and sell at the live Bid.  
> Under these strict frictions, our selective trading policy generated a **66.7% win rate, a +2.14% net return, a 1.18 annualized Sharpe ratio, and a -0.62% maximum drawdown**."*

#### Q11: "What would happen to your strategy if you traded every tick without abstention?"
> **Answer:**  
> *"If you force the model to trade every tick at raw 54%–56% accuracy, the 8 bps round-trip taker fees completely destroy capital. In our simulations, full-coverage trading resulted in an annualized Sharpe ratio of **-1.98** and rapid equity drawdown. Selective abstention is mathematically necessary to produce a positive expected value."*

---

### Category D: Low-Latency Inference, INT8 Quantization & CUDA Optimization

#### Q12: "How did you reduce CPU inference latency from 18.5ms to 2.8ms?"
> **Answer:**  
> *"We applied PyTorch **INT8 Dynamic Quantization** (`torch.quantization.quantize_dynamic`) targeting `nn.Linear` and `nn.LSTM` modules. This converts 32-bit floating-point weights into 8-bit integers while preserving 32-bit activations, enabling high-throughput execution on CPU vector units (AVX-512). This reduced the model binary from **3.91MB to 1.04MB** (a 73.4% compression) and dropped single-tick CPU latency from **18.5ms to 2.8ms** (an 84.8% speedup) with zero loss in classification F1."*

#### Q13: "What performance did you achieve on CUDA GPUs?"
> **Answer:**  
> *"On an NVIDIA GeForce RTX 3050 Laptop GPU (6GB VRAM), we utilized PyTorch CUDA acceleration with cuDNN tensor ops. The complete 128-feature extraction across 1,500 LOB depth snapshots completed in **0.01 seconds**, and single-batch forward passes executed in **< 1.2ms**, providing substantial throughput headroom for high-frequency trading loops."*

#### Q14: "How does the model maintain thread safety during live data updates?"
> **Answer:**  
> *"Our inference engine maintains a pre-allocated circular NumPy buffer of shape `(100, 128)` protected by a `threading.Lock()`. New snapshots overwrite the oldest index using modular pointer arithmetic, eliminating dynamic array reallocations. Inference runs on a snapshot copy, ensuring continuous zero-jitter execution without lock contention."*

---

### Category E: Failure Modes, Regularization & Distribution Drift

#### Q15: "How does the system detect when market regimes shift (concept drift)?"
> **Answer:**  
> *"We implemented a **Population Stability Index (PSI)** drift detector. It establishes quantile reference bins from baseline training data and evaluates incoming streaming feature distributions.
> - $\text{PSI} < 0.10$: Distribution is stable.
> - $0.10 \le \text{PSI} < 0.25$: Moderate drift; triggers warning telemetry.
> - $\text{PSI} \ge 0.25$: Critical regime shift (such as sudden volatility explosions); triggers an automated alert to halt trade execution and retrain model weights."*

#### Q16: "What happens during a sudden flash crash?"
> **Answer:**  
> *"During a flash crash, two built-in safeguards protect the model:
> 1. **Huber Loss Regression Safeguard:** Huber loss switches to linear absolute error for large return spikes, preventing gradient explosion during training and stabilizing return representations.
> 2. **Quantile Uncertainty Expansion:** Extreme market volatility widens the quantile interval ($q_{90} - q_{10} \gg \text{threshold}$), which causes the Selective Classifier to immediately abstain from taking positions until book depth stabilizes."*

---

# 6. Cheat Sheet: Key Numbers & Facts to Memorize

Keep these verified empirical numbers on hand for technical grilling:

| Metric / Parameter | Value | What It Demonstrates |
| :--- | :---: | :--- |
| **Microstructure Features** | **128** | Micro-prices (L1/L5), OFI, Kyle's Lambda, VPIN, 20-level spreads, multi-horizon volatility |
| **Snapshot Sampling** | **100ms** | 10 snapshots/sec; optimal balance between alpha decay and market noise |
| **Historical Context** | **100 ticks (10s)** | Lookback horizon processed by LSTM and Multi-Head Attention |
| **Prediction Horizon** | **100 ticks (10s)** | Multi-step forward horizon $k=100$ for return and direction labeling |
| **Total Trainable Parameters**| **1.31 Million** | Compact, high-throughput institutional neural architecture |
| **Ablation F1 Improvement** | **+19.6% (37.2% vs 31.1%)** | Proves Transformer superiority over DeepLOB CNN baseline |
| **Raw Baseline Accuracy** | **54.1% - 56.8%** | Full-coverage accuracy across all market ticks before gating |
| **Actionable Directional Acc** | **86.8%** | Gated accuracy under Selective Classification ($\tau \ge 0.50$ at 72% coverage) |
| **High-Conviction Precision**| **100.0%** | Accuracy on highest-conviction trade signals ($\tau \ge 0.55$) |
| **CPU Inference Latency** | **2.8 ms** | 84.8% reduction from 18.5ms FP32 via INT8 dynamic quantization |
| **GPU Inference Latency** | **< 1.2 ms** | Executed on NVIDIA GeForce RTX 3050 CUDA GPU |
| **Binary Model Size** | **1.04 MB** | 73.4% compression from 3.91MB FP32 checkpoint |
| **Execution Frictions** | **4.0 bps fee + 0.5 spread** | Realistic exchange cost simulation (taker fee + half-spread slippage) |
| **Backtest Win Rate** | **66.67%** | Active trade win rate after full fee and slippage deduction |
| **Net Simulated P&L** | **+2.14%** | Net positive capital growth ($102,136 on $100k capital) |
| **Annualized Sharpe Ratio** | **1.18** | Institutional risk-adjusted return (vs -1.98 without selective gating) |
| **Maximum Drawdown (MDD)** | **-0.62%** | Tightly controlled downside risk profile |
| **Profit Factor** | **2.61** | Ratio of gross trading profits to gross trading losses |
| **Unit Test Coverage** | **37 / 37 Tests (100%)** | All modules verified via Pytest (`tests/test_flux.py`, `test_models.py`, etc.) |

---

### 💡 Pro Interview Tip: The 3-Step Structure for Answering Any Technical Question
When asked about any technical choice in this project, use this structured response formula:
1. **The Microstructure Problem:** *"In high-frequency order books, feature X is noisy / non-spatial / fee-heavy..."*
2. **The Deep Learning Mechanism:** *"To address this mathematically, I implemented Y (e.g. VSN / Dilated Convolutions / Focal Loss / Selective Gating)..."*
3. **The Empirical Metric:** *"This improved our metric from A to B (e.g., boosted F1 by 20%, cut latency by 85%, or lifted actionable accuracy to 86.8% with a 1.18 Sharpe after fees)."*
