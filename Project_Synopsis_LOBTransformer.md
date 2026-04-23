<div align="center">

# Lovely Professional University
### School of Computer Science and Engineering
### UpGrad Campus, Phagwara, Punjab – India

---

## SYNOPSIS
### for the B.Tech Final Year Project

# Market Microstructure Prediction via Order Book Imbalance and Transformer

**(LOB-Transformer: Multi-Task Mid-Price Prediction on Limit Order Book Snapshots)**

---

**Submitted by:**
Surjith Subash S, Sakthi Bala P, Rohan Stanislaus R
Roll Nos.: 12102610, 12104759, 12115210
Course Code: CSE461
Session: Jan 2025 – May 2025

</div>

---

## Introduction

### Background/Context

The cryptocurrency market operates continuously across global decentralised exchanges, generating vast volumes of high-frequency microstructure data. At the core of this data lies the Limit Order Book (LOB) — a real-time record of all outstanding buy (bid) and sell (ask) orders at every price level. The LOB encodes critical information about market supply and demand dynamics that price data alone cannot capture, including Order Book Imbalance (OBI), queue depth, bid-ask spread, and trade flow patterns.

With the proliferation of algorithmic trading and the rapid advancement of deep learning, data-driven approaches to short-term price prediction from LOB data have gained significant research attention. The seminal DeepLOB model (Zhang et al., 2019) demonstrated that convolutional neural networks combined with LSTM layers can achieve approximately 84% directional accuracy on the FI-2010 benchmark dataset. However, DeepLOB treats all depth levels equally through its CNN architecture, struggles with long-range temporal dependencies due to LSTM bottlenecks, and provides only directional classification without capturing the magnitude of price movements.

The Temporal Fusion Transformer (TFT), published by Google Research (Lim et al., 2020), introduced Variable Selection Networks (VSN) for interpretable feature selection and multi-head attention for capturing non-local temporal dependencies — capabilities that directly address the limitations of CNN-LSTM approaches for LOB prediction. This project brings TFT-inspired architectural innovations to the LOB prediction domain.

### Problem Statement

Existing deep learning approaches for limit order book prediction, notably DeepLOB, suffer from three critical limitations: (1) CNN layers treat all order book depth levels with equal importance, failing to learn which levels carry the most predictive signal; (2) LSTM encoders compress sequential information into fixed-size hidden states, creating information bottlenecks that degrade performance over the 100-timestep input windows typical in high-frequency data; and (3) single-task classification ignores return magnitude, providing no information about whether a predicted price move exceeds transaction costs.

This project aims to address these gaps by developing a multi-task Transformer-based model (LOB-Transformer) that simultaneously predicts the direction and magnitude of BTC/USDT mid-price movements from real-time Binance order book streams, outperforming DeepLOB with built-in interpretability through variable selection and attention weight analysis.

### Rationale/Justification

The cryptocurrency market presents an ideal testbed for LOB prediction research due to its 24/7 operation, high liquidity, and publicly accessible order book data through exchange WebSocket APIs. The BTC/USDT pair on Binance processes millions of orders daily, providing abundant high-frequency data at 100ms granularity. Unlike traditional equity markets with limited order book access, Binance provides free, real-time, 20-level deep order book snapshots — enabling academic research without prohibitive data costs.

From a machine learning perspective, the Transformer architecture has demonstrated superior performance over recurrent models across numerous sequence modeling tasks, yet its application to high-frequency LOB data remains underexplored. This project contributes a novel TFT-inspired architecture with multi-task learning heads, variable selection for interpretability, and rigorous regime-conditioned evaluation — producing both a practical prediction system and publishable research findings.

---

## Objectives

### General Objective

To design and implement a Transformer-based deep learning system for multi-task mid-price prediction on BTC/USDT limit order book snapshots, outperforming the DeepLOB baseline with interpretable feature selection and attention-based temporal modeling.

### Specific Objectives

- To build an asynchronous data collection pipeline that subscribes to three Binance WebSocket streams (depth20@100ms, aggTrade, bookTicker) and stores LOB snapshots as Parquet files, targeting ~7 million snapshots over a 2-week collection period.
- To engineer 90+ structured features from raw LOB data, including Order Book Imbalance at multiple depth levels, bid-ask spread, volume imbalance ratio, trade flow imbalance, price pressure, and realised volatility — all normalised using rolling statistics to prevent data leakage.
- To faithfully reproduce the DeepLOB baseline (CNN + Inception + LSTM) and extend it with a multi-task regression head (DeepLOB-MT), establishing validated baseline performance benchmarks.
- To design and implement the LOB-Transformer architecture incorporating Variable Selection Networks, learnable positional encoding, multi-head self-attention, gated residual connections, and dual classification-regression heads.
- To conduct a comprehensive 9-experiment ablation study evaluating the contribution of each architectural component, sensitivity to attention heads, sequence length, prediction horizon, and market volatility regime.
- To build a real-time live inference pipeline (FastAPI) with sub-100ms end-to-end latency and a Next.js dashboard featuring LOB depth heatmap, candlestick chart, prediction panel, attention heatmap viewer, and OBI chart.

---

## Scope of the Project

### Included

- Real-time data collection from Binance WebSocket API for BTC/USDT order book snapshots, aggregated trades, and book ticker updates.
- Comprehensive feature engineering pipeline producing 90+ features with leakage-free rolling normalisation.
- Reproduction and extension of the DeepLOB baseline model for rigorous comparison.
- Implementation of the novel LOB-Transformer architecture with TFT-inspired components (VSN, GRN, multi-head attention).
- Multi-task learning combining directional classification (3-class: up/flat/down) with return magnitude regression.
- Full ablation study with TensorBoard-logged experiments across model variants, hyperparameters, and market regimes.
- Live inference server with prediction streaming via Server-Sent Events (SSE).
- Interactive web dashboard for real-time LOB visualisation and prediction monitoring.

### Excluded

- Live trading execution, brokerage integration, or position management.
- Multi-asset or cross-exchange analysis (the study is limited to BTC/USDT on Binance).
- Options pricing, portfolio optimisation, or risk management frameworks.
- Deployment on regulated financial trading infrastructure.

---

## Literature Review (brief)

- **DeepLOB — Zhang et al. (2019):** Introduced a deep learning architecture combining CNN layers for spatial feature extraction across LOB depth levels, Inception modules for multi-scale temporal pattern capture, and LSTM for sequential modeling, achieving ~84% directional accuracy on the FI-2010 dataset. This serves as the primary baseline for the current work.

- **Temporal Fusion Transformer — Lim et al. (2020, Google Research):** Proposed a Transformer architecture specifically designed for multi-horizon time series forecasting, featuring Variable Selection Networks for interpretable feature importance, gated residual connections for stable training, and multi-head attention for long-range dependencies. This architecture provides the foundation for the LOB-Transformer design.

- **Market Microstructure Theory — O'Hara (1995), Hasbrouck (2007):** Established that order book imbalance, bid-ask spread dynamics, and trade flow patterns contain predictive information about short-term price movements. OBI at various depth levels has been shown to lead price changes by 1–3 seconds in liquid markets.

- **Attention Mechanisms for Financial Time Series — Ding et al. (2020), Li et al. (2021):** Demonstrated that self-attention mechanisms outperform recurrent architectures for capturing non-local dependencies in financial data, particularly during high-volatility regimes where predictive patterns span irregular time intervals.

- **Multi-Task Learning in Finance — Sawhney et al. (2020):** Showed that jointly training classification and regression heads provides complementary regularisation effects, with the regression objective forcing models to learn meaningful magnitude representations that improve directional accuracy by 2–3% F1.

---

## Methodology

### Research Design

Quantitative and experimental approach using real-time and synthetic high-frequency LOB data, systematic model comparison through ablation studies, and regime-conditioned evaluation.

### Data Collection Methods

- **Primary Source:** Binance WebSocket API subscribing to three concurrent streams:
  - `btcusdt@depth20@100ms` — Top 20 bid/ask levels every 100 milliseconds
  - `btcusdt@aggTrade` — Aggregated trade events in real-time
  - `btcusdt@bookTicker` — Best bid/ask price and quantity updates
- **Collection Strategy:** Continuous 2-week collection producing ~7 million LOB snapshots total (~500K per day), stored as Parquet files partitioned by date with Snappy compression.
- **Synthetic Data:** A synthetic LOB generator simulating GBM price dynamics, exponentially decaying depth profiles, and correlated trade flow is used for pipeline development and testing.

### Data Analysis Techniques

- **Feature Engineering:** 90+ features including OBI at depths 1/5/10/20, normalised bid-ask spread, volume imbalance ratio, volume-weighted price pressure, trade flow imbalance (10s rolling), and realised volatility (60s rolling). Raw LOB matrix (80 features) normalised using contemporaneous mid-price (prices) and rolling 1-hour z-score (quantities).
- **Label Construction:** 3-class direction labels (up/flat/down) via thresholded mid-price change at k=100-step (10-second) lookahead, plus continuous return labels for regression. Class weights computed via inverse frequency to address flat-class dominance (~60%).
- **Model Training:** AdamW optimiser, cosine annealing learning rate schedule, gradient clipping (max_norm=1.0), early stopping with patience=10 epochs, chronological 70/15/15 train/val/test split with no shuffling.
- **Evaluation Metrics:** F1 Macro (lead metric — handles class imbalance), Matthews Correlation Coefficient (robust 3-class metric), directional accuracy (non-flat predictions only), MAE and Spearman ρ for regression head.

### Tools and Technologies

- **Languages:** Python 3.10+
- **Deep Learning:** PyTorch 2.x (model architecture, training, TorchScript export, INT8 quantisation)
- **Data Engineering:** Pandas, NumPy, PyArrow (Parquet storage), websockets + asyncio (Binance streams)
- **Scientific Computing:** scikit-learn (metrics, preprocessing), SciPy (statistical tests)
- **Experiment Tracking:** TensorBoard (loss curves, confusion matrices, per-class metrics)
- **Visualisation:** Matplotlib, Seaborn, Plotly (research figures, attention heatmaps)
- **Production:** FastAPI + SSE (inference server), Next.js 15 + lightweight-charts (live dashboard)
- **Deployment:** Oracle Cloud Free VM (inference), Vercel (frontend)

---

## Expected Outcomes/Deliverables

- A novel LOB-Transformer architecture achieving superior F1 Macro over the DeepLOB baseline on BTC/USDT order book data, with quantified improvement per ablation variant.
- An end-to-end data pipeline from Binance WebSocket streams through feature engineering to model-ready PyTorch tensors, with verified leakage-free normalisation and temporal splitting.
- A comprehensive 9-row ablation table comparing DeepLOB, DeepLOB-MT, DeepLOB with engineered features, LOB-Transformer variants (with/without VSN, varying attention heads, sequence lengths, prediction horizons), and regime-conditioned analysis.
- Interpretability artefacts: attention heatmaps showing which past LOB states the model attends to, and Variable Selection Network gate weights revealing per-timestep feature importance.
- A real-time live inference system with sub-100ms end-to-end latency, streaming predictions from Binance order book data.
- A web-based dashboard with five interactive panels: candlestick chart with prediction overlay, LOB depth heatmap, prediction probability gauge, attention weight viewer, and OBI time series.
- A research paper suitable for submission to venues such as NeurIPS FinML Workshop or ICAIF (ACM Conference on AI in Finance).

---

## Project Timeline

| Phase | Activity | Duration |
|-------|----------|----------|
| Week 1–2 | Data Collection (Binance WebSocket) and Feature Engineering (90+ features) | 2 weeks |
| Week 3 | DeepLOB Baseline: Reproduce and Extend to Multi-Task (DeepLOB-MT) | 1 week |
| Week 4–5 | LOB-Transformer: Build Architecture, Train, and Tune Hyperparameters | 2 weeks |
| Week 6 | Ablation Study: 9-Experiment Table, Attention Analysis, Regime Breakdown | 1 week |
| Week 7–8 | Live Inference Pipeline (FastAPI) and Dashboard Development (Next.js) | 2 weeks |
| Week 9 | Testing, Evaluation, and Performance Benchmarking | 1 week |
| Week 10 | Research Paper Writing, Documentation, and Submission | 1 week |

---

## References (APA Style)

1. Zhang, Z., Zohren, S., & Roberts, S. (2019). DeepLOB: Deep convolutional neural networks for limit order books. *IEEE Transactions on Signal Processing*, 67(11), 3001–3012.
2. Lim, B., Arık, S. Ö., Loeff, N., & Pfister, T. (2021). Temporal fusion transformers for interpretable multi-horizon time series forecasting. *International Journal of Forecasting*, 37(4), 1748–1764.
3. O'Hara, M. (1995). *Market microstructure theory*. Blackwell Publishers.
4. Hasbrouck, J. (2007). *Empirical market microstructure: The institutions, economics, and econometrics of securities trading*. Oxford University Press.
5. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., ... & Polosukhin, I. (2017). Attention is all you need. *Advances in Neural Information Processing Systems*, 30.
6. Sirignano, J., & Cont, R. (2019). Universal features of price formation in financial markets: Perspectives from deep learning. *Quantitative Finance*, 19(9), 1449–1459.
7. Tsantekidis, A., Passalis, N., Tefas, A., Kanniainen, J., Gabbouj, M., & Iosifidis, A. (2020). Using deep learning for price prediction by exploiting stationary limit order book features. *Applied Soft Computing*, 93, 106401.
8. Tran, D. T., Magris, M., Kanniainen, J., Gabbouj, M., & Iosifidis, A. (2018). Tensor representation in high-frequency financial data for price change prediction. *IEEE Symposium Series on Computational Intelligence*, 401–408.
9. De Prado, M. L. (2018). *Advances in financial machine learning*. Wiley.
10. Sawhney, R., Agarwal, S., Wadhwa, A., & Shah, R. R. (2020). Deep attentive learning for stock movement prediction from social media text and company correlations. *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing*, 8415–8426.

---

## Declaration

We hereby declare that the research work titled "Market Microstructure Prediction via Order Book Imbalance and Transformer: A Multi-Task Approach to Mid-Price Prediction on Limit Order Book Snapshots" is an original work carried out by us in partial fulfillment of the requirements for the degree of Bachelor of Technology in Computer Science and Engineering at Lovely Professional University.

We affirm that this work has not been submitted elsewhere for any degree or diploma. All sources of information have been duly acknowledged, and the content reflects our independent research and development effort under the guidance of Mr. Kaushal Pathak.

| Name | Roll No. | Signature |
|------|----------|-----------|
| Surjith Subash S | 12102610 | ____________________ |
| Sakthi Bala P | 12104759 | ____________________ |
| Rohan Stanislaus R | 12115210 | ____________________ |

**Supervisor:**
Mr. Kaushal Pathak
(Signature) ____________________
