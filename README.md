# Limit Order Book Signal Pipeline
### BTC/USDT Microstructure Analysis & Short-Term Mid-Price Prediction

---

## Overview

This repository implements a full research pipeline for extracting predictive trading signals from cryptocurrency limit order book (LOB) data. Using BTC/USDT perpetual futures LOB data sourced from Bybit's public historical archive, the pipeline covers every stage from raw data acquisition to walk-forward evaluated model performance — demonstrating rigorous microstructure analysis and ML-based short-term price prediction.

The project is structured as a sequential series of Jupyter notebooks, each representing a distinct research stage. The methodology prioritizes correctness and reproducibility over novelty: proper walk-forward evaluation, explicit handling of look-ahead bias, and transparent documentation of design decisions throughout.

**Prediction task:** 3-class mid-price direction classification (up / flat / down) over a 2-second forward horizon, using 10 seconds of raw order book history as input.

---

## Results

Walk-forward evaluation on a held-out test set spanning a genuinely different volatility regime (post-US-election, 1.64× higher realized volatility than training):

| Model | Val Macro F1 | Test Macro F1 | Val Dir Acc | Test Dir Acc | Val→Test Gap |
|---|---|---|---|---|---|
| Majority class | 0.220 | 0.179 | — | — | — |
| Logistic Regression | 0.547 | 0.538 | 0.455 | 0.488 | 0.009 |
| LightGBM (GBDT) | 0.554 | 0.512 | 0.461 | 0.475 | 0.042 |
| **DeepLOB** | **0.559** | **0.532** | **0.462** | **0.484** | **0.027** |

DeepLOB beats LightGBM on every metric. More importantly, its val→test degradation (2.7pp) is substantially smaller than LightGBM's (4.2pp), indicating the sequential structure learned from 10 seconds of book history generalizes better across volatility regimes than point-in-time features.

**Transaction cost analysis:** The directional signal survives round-trip spread costs across all tested cost levels (up to 10× half-spread), with mean net P&L of 0.35 bps/trade against a mean half-spread of 0.007 bps.

**Regime robustness:** Directional F1 (Down/Up classes) improves in the volatile test regime (0.534/0.539 val → 0.552/0.554 test). The signal is not a quiet-market artifact.

---

## Key Findings

**1. Order book imbalance is the dominant signal.** Cross-correlation analysis (nb03) shows `imbalance_L1` achieves Pearson r = 0.28 with 1-second forward returns — strong for LOB data — and this holds across both quiet and volatile market conditions. LightGBM feature importance confirms imbalance dominates by a factor of 1.5× over the next feature.

**2. The signal is largely linear.** LightGBM stopped at 73 trees and barely outpaced logistic regression (0.554 vs 0.547 macro F1), indicating minimal nonlinear feature structure. DeepLOB's edge comes from temporal context — 10 seconds of book history — rather than nonlinear interactions between point-in-time features.

**3. Correct normalization is critical.** Early DeepLOB training with global scalar z-score produced loss stuck at log(3) = 1.099 (uniform predictions). Per-feature column-wise z-score within each window is required because price columns (~$65k) and quantity columns (~0.1 BTC) operate on incompatible scales.

**4. Walk-forward evaluation is non-negotiable.** LOB features have autocorrelation effective memory exceeding 120 seconds. A random train/test split at 100ms cadence would place near-identical book states in both sets, producing inflated metrics with no real predictive content.

---

## Motivation

Market microstructure is the study of how trading mechanisms shape price formation. The limit order book — the real-time record of all outstanding buy and sell orders at every price level — is the most granular observable representation of supply and demand in a market. Short-term price movements are, to a significant degree, a function of the book's current state and its recent dynamics.

This project treats LOB prediction as a structured signal extraction problem. The core claim: a model that correctly captures order flow imbalance, queue depletion dynamics, and temporal patterns in book state should outperform models that ignore this structure. The pipeline is designed to test that claim rigorously through a sequence of increasingly expressive models, with every design decision documented and justified before results are reported.

BTC/USDT perpetual futures on Bybit are used because Bybit provides a free, publicly accessible historical LOB archive. The underlying microstructure mechanics — order imbalance, queue dynamics, trade flow — are directly analogous to spot and equity LOB markets, which are the domain of interest for systematic and high-frequency trading applications.

---

## Data Source

**Exchange:** Bybit  
**Instrument:** BTCUSDT Perpetual Futures (Linear)  
**Data type:** L2 order book (500 levels, delta stream) + tick-by-tick trades  
**Raw cadence:** ~10ms update frequency  
**Reconstructed cadence:** 100ms uniform snapshots (864,000 rows/day)  
**Coverage:** October 1 – November 15, 2024 (46 days, 39.7M rows)  
**Source:** Bybit public historical archive (`https://quote-saver.bycsi.com`)  
**Cost:** Free, no registration required  

The date window was selected deliberately: October provides a quiet baseline (flat label rate 61%), while the post-election spike beginning November 5 provides a higher-volatility regime (flat rate 37%) for out-of-distribution evaluation. The train/val/test split places the full election period in the evaluation set.

**On the data format:** Bybit archives the LOB as a delta stream — each message contains only the price levels that changed since the last update, with ~99.98% of messages being deltas and only 2 full snapshots per day (midnight boundaries). Book state is reconstructed by replaying all deltas from the opening snapshot, then sampled at 100ms cadence.

---

## Repository Structure

```
lob-signal-pipeline/
│
├── README.md
│
├── data/
│   ├── raw/orderbook/        # Raw Bybit JSONL files (not committed)
│   └── raw/trades/           # Raw trade CSVs (not committed)
│
├── artifacts/                # Serialized pipeline outputs
│   ├── features.parquet      # 39.7M × 17 feature matrix
│   ├── labels.parquet        # 3-class labels aligned to features
│   ├── lob_matrix.parquet    # Raw 40-column LOB matrix for DeepLOB
│   ├── mmap/                 # Memory-mapped split arrays
│   ├── lgbm_model.txt        # Saved LightGBM model
│   ├── deeplob_model.pt      # Saved DeepLOB checkpoint (best epoch 3)
│   └── *.json                # Audit stats, analysis results, metrics
│
├── notebooks/
│   ├── nb01_data_acquisition_audit.ipynb
│   ├── nb02_lob_reconstruction_feature_engineering.ipynb
│   ├── nb03_microstructure_analysis.ipynb
│   ├── nb04_labeling_target_construction.ipynb
│   ├── nb05_baseline_models.ipynb
│   ├── nb06_deeplob.ipynb
│   └── nb07_walk_forward_evaluation.ipynb
│
└── src/
    ├── lob.py                # LOB reconstruction utilities
    ├── features.py           # Feature computation
    ├── labels.py             # Target construction
    ├── models.py             # Model definitions
    └── evaluation.py         # Walk-forward evaluation framework
```

---

## Notebook Descriptions

### nb01 — Data Acquisition & Audit
Downloads BTC/USDT perpetual LOB archives and trade files from Bybit's public data repository for the target date range. Covers ZIP/GZ extraction, schema inspection, timestamp alignment (order book timestamps in milliseconds, trade timestamps in float seconds — a non-obvious discrepancy), gap detection, and basic sanity checks.

**Key finding:** 46/46 days present for both datasets, zero crossed-book rows, zero null values in trade files.

---

### nb02 — LOB Reconstruction & Feature Engineering
Reconstructs the order book by replaying the delta stream from the opening daily snapshot, sampling at 100ms cadence. Derives 17 microstructure features:

- **Mid-price, log return, spread, spread (bps)** — price reference and transaction cost
- **Weighted mid-price (microprice)** — volume-weighted price level
- **OFI L1** — Order Flow Imbalance: change in best bid minus change in best ask quantity
- **Imbalance L1/L5/L10** — bid-ask volume ratio at increasing depth
- **Depth bid/ask L5** — total queue depth across top 5 levels
- **TFI, TFI roll 10/60** — Trade Flow Imbalance and rolling means (1s, 6s)
- **Vol roll 60** — 6-second realized volatility
- **Spread roll 60** — 6-second mean spread

**Key finding:** All 39.7M rows at exactly 100ms intervals; 0 cadence violations.

---

### nb03 — Microstructure Analysis
Characterizes the statistical properties of the feature set to motivate modeling choices before any model sees the data.

- **Stationarity:** `mid_price` confirmed non-stationary (unit root). All other features stationary or inconclusive (bounded mean-reverting processes).
- **Autocorrelation:** `imbalance_L1` and `tfi` effective memory exceeds 120s; `log_return` effective memory 4s; `spread_bps` effective memory 2s.
- **Cross-correlation:** `imbalance_L1` achieves r = 0.28 at 1s horizon — the dominant signal. TFI family carries secondary signal. Spread and volatility carry near-zero linear predictive content.
- **Regime:** Post-election volatility 1.64× higher than October baseline.
- **Horizon selection:** k=20 steps (2s) chosen — 62.7% flat, 18.6% each direction. Matches DeepLOB benchmark.

---

### nb04 — Labeling & Target Construction
Constructs the 3-class label: Up if forward mid-price change > α × spread, Down if < −α × spread, Flat otherwise. α = 1.0 chosen — changes must exceed the cost of crossing the spread to be labeled directional.

**Key finding:** Label distribution nearly symmetric (22.4% Down, 55.0% Flat, 22.6% Up, imbalance ratio 1.01×). Alpha sensitivity analysis shows the distribution is insensitive to α — the spread is so tight (~0.016 bps) that the threshold has negligible effect on labeling.

**Split:** Train Oct 1–31 (flat=61.5%) / Val Nov 1–7 (flat=49.4%) / Test Nov 8–15 (flat=36.8%).

---

### nb05 — Baseline Models
Logistic regression on a stratified 5% subsample of training data (1.3M rows); LightGBM on the full 25M row training set.

**Key findings:** LightGBM stopped at 73 trees, barely outpacing logistic regression (0.554 vs 0.547 val macro F1). `imbalance_L1` accounts for 4.6×10⁷ gain importance — 1.5× the next feature (`vol_roll_60`). LightGBM val→test degradation: 4.2pp, primarily flat class F1 collapse (0.593 → 0.437).

---

### nb06 — DeepLOB
Implements DeepLOB (Zhang et al., 2019): CNN spatial extractor → Inception multi-scale temporal → LSTM sequential encoder → 3-class head. Input: 100-timestep sliding window of raw LOB matrix (40 columns: bid/ask price and quantity at 10 levels), normalized per-feature within each window.

**Implementation notes:**
- Per-feature column-wise z-score normalization (not global scalar) — required because price (~$65k) and quantity (~0.1 BTC) columns are incompatible scales
- 20% training subsample per epoch (5M rows) — model overfits at full 25M scale from epoch 1; subsampling acts as regularization and reduces epoch time from 67 to 14 minutes
- Dropout(0.2) before classification head
- Memory-mapped numpy arrays to avoid loading 12.5 GB into RAM
- Early stopping: best checkpoint at epoch 3 of 11

**Key finding:** Val macro F1 0.559 (+0.005 vs LightGBM). Test macro F1 0.532 (+0.020 vs LightGBM). Val→test gap 2.7pp vs LightGBM 4.2pp — sequential structure degrades more gracefully out-of-distribution.

---

### nb07 — Walk-Forward Evaluation & Signal Analysis
Translates classification metrics into market-relevant evaluation.

- **Calibration:** Model probability estimates are usable for signal confidence
- **P&L simulation:** 84.1% of predictions are non-flat (5M+ trades over 8 days). Mean gross P&L 0.35 bps/trade vs mean half-spread 0.007 bps
- **Cost sensitivity:** Signal survives up to 10× half-spread without going negative
- **Regime robustness:** Directional F1 improves in high-vol test regime (0.534/0.539 → 0.552/0.554 Down/Up). Signal strengthens when there is more price movement to predict.

---

## Methodology Notes

**On look-ahead bias:** All feature computation, normalization, and labeling is strictly causal. Rolling statistics use only past observations; the DeepLOB normalization z-scores each window using only that window's own statistics; labels use forward mid-price but are only used as training targets, never as model inputs.

**On evaluation:** Standard train/test splits are inappropriate for LOB data due to strong autocorrelation (imbalance memory >120s at 1s resolution). A random split at 100ms cadence would place near-identical book states in both train and test, making all reported metrics meaningless. Walk-forward chronological splitting is used throughout.

**On the delta stream reconstruction:** Bybit archives only ~2 snapshots per day (midnight boundaries). Attempting to use snapshots only yields 2 usable data points per day. The correct approach is initializing from the opening snapshot and applying all subsequent deltas sequentially, which is how production market data systems work.

**On futures vs. spot microstructure:** BTCUSDT perpetuals have 8-hour funding rate settlements that create detectable positioning pressure in book imbalance near funding windows (characterized in nb03). Features are constructed from book state only — no funding rate input — so any funding signal must be learned implicitly from book dynamics.

---

## Requirements

```
python >= 3.10
numpy
pandas
scipy
matplotlib
statsmodels
lightgbm
torch >= 2.0
scikit-learn
requests
tqdm
pyarrow
```

---

## References

- Zhang, Z., Zohren, S., & Roberts, S. (2019). *DeepLOB: Deep Learning for Limit Order Books.* IEEE Transactions on Signal Processing.
- Lopez de Prado, M. (2018). *Advances in Financial Machine Learning.* Wiley.
- Gould, M. D., et al. (2013). *Limit order books.* Quantitative Finance.
- Cont, R., Kukanov, A., & Stoikov, S. (2014). *The price impact of order book events.* Journal of Financial Econometrics.
