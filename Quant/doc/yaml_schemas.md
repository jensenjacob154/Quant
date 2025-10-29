# YAML Configuration Schemas

## 1. Model Instance Configuration

**Purpose:** Define a single model with fixed parameters for production use.

**File:** `configs/models/{model_name}.yaml`

```yaml
schema_type: model

# Model identification
name: "macd_trend_follower"
version: "1.0.0"
description: "MACD-based trend following model"

# Model type classification
type: "base"  # Options: base, auxiliary, meta
category: "trend_following"  # For base models: trend_following, mean_reversion

# Model class to instantiate
class: "MACDModel"
module: "models.trend.macd"

# Historical data requirements
lookback_history: 50  # Days needed for prediction
training_history: 252  # Days needed for training (1 year)
retrain_frequency: 21  # Retrain every 21 days (monthly)

# State management
warm_start: true
save_path: "models/saved_states/macd_trend_follower.pkl"

# Model parameters (fixed values)
parameters:
  short_period: 12
  long_period: 26
  signal_period: 9
  threshold: 0.02  # Signal threshold
  use_histogram: true
  
# Features required by this model
required_features:
  - "close"
  - "volume"
  - "EMA_12"
  - "EMA_26"
  
# Optional auxiliary model dependencies
auxiliary_dependencies: []  # e.g., ["volatility_predictor"]

# Model-specific settings
settings:
  normalize_inputs: true
  confidence_method: "sigmoid"  # How to calculate confidence scores
  min_confidence: 0.3
```

---

## 2. Hyperparameter Tuning Configuration

**Purpose:** Define parameter search space for optimization.

**File:** `configs/tuning/{model_name}_tuning.yaml`

```yaml
schema_type: tuning

# Base model configuration
base_model:
  name: "macd_trend_follower_tuning"
  type: "base"
  class: "MACDModel"
  module: "models.trend.macd"
  
  # Fixed parameters
  lookback_history: 50
  training_history: 252
  retrain_frequency: 21

# Hyperparameter search space
hyperparameters:
  short_period:
    type: "categorical"
    values: [8, 10, 12, 15]
    default: 12
    group: "signal"
    tuning_priority: "high"
    affects_features: true
    feature_template: ["EMA_{value}"]
    description: "MACD short period"
  
  long_period:
    type: "int"
    range: [20, 40]
    step: 2
    default: 26
    group: "signal"
    tuning_priority: "high"
    affects_features: true
    feature_template: ["EMA_{value}"]
    description: "MACD long period"
  
  signal_period:
    type: "int"
    range: [7, 12]
    step: 1
    default: 9
    group: "signal"
    tuning_priority: "medium"
    description: "Signal line period"
  
  threshold:
    type: "float"
    range: [0.001, 0.05]
    step: 0.001
    log: false
    default: 0.02
    group: "decision"
    tuning_priority: "high"
    description: "Signal threshold for trades"
  
  use_histogram:
    type: "categorical"
    values: [true, false]
    default: true
    group: "signal"
    tuning_priority: "low"
    description: "Use MACD histogram for signals"
  
  min_confidence:
    type: "float"
    range: [0.1, 0.5]
    step: 0.05
    default: 0.3
    group: "decision"
    tuning_priority: "medium"
    description: "Minimum confidence threshold"

# Tuning configuration
tuning:
  n_trials: 100
  n_jobs: 4  # Parallel trials
  timeout: 3600  # 1 hour max
  
  # Optimization objective
  objective:
    metric: "sharpe_ratio"  # Primary metric
    direction: "maximize"
  
  # Multi-objective optimization (optional)
  objectives:
    - metric: "sharpe_ratio"
      direction: "maximize"
      weight: 0.5
    - metric: "max_drawdown"
      direction: "minimize"
      weight: 0.3
    - metric: "win_rate"
      direction: "maximize"
      weight: 0.2
  
  # Optuna sampler
  sampler:
    type: "TPESampler"  # Options: TPESampler, RandomSampler, GridSampler
    seed: 42
    n_startup_trials: 10
  
  # Pruning (early stopping)
  pruner:
    type: "MedianPruner"
    n_startup_trials: 5
    n_warmup_steps: 10
    interval_steps: 1

# Early stopping conditions
early_stopping:
  enabled: true
  conditions:
    - type: "null_prediction_rate"
      threshold: 0.8  # Stop if >80% null predictions
    - type: "baseline_underperformance"
      baseline: "buy_and_hold"
      threshold: -0.2  # Stop if >20% worse than baseline
    - type: "consecutive_losses"
      threshold: 20
    - type: "insufficient_trades"
      min_trades: 10
    - type: "sharpe_ratio"
      threshold: -0.5

# Cross-validation settings
cross_validation:
  stocks_per_chunk: 10
  train_test_ratio: 0.8
  n_folds: 5  # Number of chunk folds to use
  
# Backtest settings for evaluation
backtest:
  initial_capital: 100000
  commission: 0.001
  slippage: 0.0005
  max_positions: 10

# Output configuration
output:
  save_best_model: true
  save_path: "models/saved_states/macd_best.pkl"
  save_study: true
  study_path: "results/tuning/macd_study.pkl"
  generate_report: true
  report_path: "results/tuning/macd_report.html"
```

---

## 3. Model Engine Configuration

**Purpose:** Define multiple models with dependencies.

**File:** `configs/engines/meta_learner_engine.yaml`

```yaml
schema_type: engine

# Engine identification
name: "meta_learner_system"
version: "1.0.0"
description: "Multi-model system with meta-learner"

# Model definitions
models:
  # Auxiliary Models (no dependencies)
  - name: "volatility_predictor"
    type: "auxiliary"
    class: "GARCHModel"
    module: "models.auxiliary.volatility"
    dependencies: []
    
    parameters:
      p: 1  # GARCH(p,q)
      q: 1
      distribution: "normal"
    
    lookback_history: 30
    training_history: 252
    retrain_frequency: 21
    warm_start: true
    save_path: "models/saved_states/volatility.pkl"
    
    required_features:
      - "close"
      - "volume"
  
  - name: "regime_detector"
    type: "auxiliary"
    class: "HMMRegimeModel"
    module: "models.auxiliary.regime"
    dependencies: []
    
    parameters:
      n_states: 3  # Bull, Bear, Sideways
      n_iter: 100
    
    lookback_history: 60
    training_history: 504  # 2 years
    retrain_frequency: 63  # Quarterly
    warm_start: true
    save_path: "models/saved_states/regime.pkl"
    
    required_features:
      - "close"
      - "volume"
      - "Volatility_20D"
  
  # Base Models (may depend on auxiliary)
  - name: "macd_trend"
    type: "base"
    category: "trend_following"
    class: "MACDModel"
    module: "models.trend.macd"
    dependencies: ["volatility_predictor"]
    
    parameters:
      short_period: 12
      long_period: 26
      signal_period: 9
      threshold: 0.02
    
    lookback_history: 50
    training_history: 252
    retrain_frequency: 21
    warm_start: true
    save_path: "models/saved_states/macd.pkl"
    
    required_features:
      - "close"
      - "EMA_12"
      - "EMA_26"
  
  - name: "rsi_mean_reversion"
    type: "base"
    category: "mean_reversion"
    class: "RSIModel"
    module: "models.mean_reversion.rsi"
    dependencies: ["regime_detector"]
    
    parameters:
      period: 14
      oversold: 30
      overbought: 70
      use_dynamic_thresholds: true
    
    lookback_history: 30
    training_history: 126
    retrain_frequency: 21
    warm_start: true
    save_path: "models/saved_states/rsi.pkl"
    
    required_features:
      - "close"
      - "RSI_14"
  
  - name: "bb_mean_reversion"
    type: "base"
    category: "mean_reversion"
    class: "BollingerBandModel"
    module: "models.mean_reversion.bollinger"
    dependencies: ["volatility_predictor"]
    
    parameters:
      period: 20
      num_std: 2.0
      use_dynamic_bands: true
    
    lookback_history: 40
    training_history: 252
    retrain_frequency: 21
    warm_start: true
    save_path: "models/saved_states/bb.pkl"
    
    required_features:
      - "close"
      - "BB_upper_20"
      - "BB_lower_20"
      - "BB_middle_20"
  
  # Meta Model (depends on base models)
  - name: "ensemble_meta"
    type: "meta"
    class: "StackedEnsembleModel"
    module: "models.meta.ensemble"
    dependencies: ["macd_trend", "rsi_mean_reversion", "bb_mean_reversion"]
    
    parameters:
      aggregation_method: "weighted_vote"  # Options: weighted_vote, stacking, confidence_weighted
      learning_algorithm: "logistic_regression"
      use_regime_context: true
      regime_model: "regime_detector"
    
    lookback_history: 60
    training_history: 252
    retrain_frequency: 21
    warm_start: true
    save_path: "models/saved_states/ensemble_meta.pkl"
    
    required_features:
      - "close"
      - "volume"

# Global feature list (union of all model features)
features:
  - "close"
  - "open"
  - "high"
  - "low"
  - "volume"
  - "EMA_12"
  - "EMA_26"
  - "RSI_14"
  - "BB_upper_20"
  - "BB_lower_20"
  - "BB_middle_20"
  - "Volatility_20D"

# Execution settings
execution:
  parallel_models: true  # Execute independent models in parallel
  cache_predictions: true
  prediction_cache_size: 1000  # Number of days to cache
  
# Monitoring and logging
monitoring:
  track_model_performance: true
  log_level: "INFO"
  log_file: "logs/engine.log"
```

---

## 4. Backtest Configuration

**Purpose:** Configure backtest parameters and evaluation.

**File:** `configs/backtest/standard_backtest.yaml`

```yaml
schema_type: backtest

# Test identification
name: "standard_long_only_backtest"
description: "Standard backtest with realistic constraints"

# Portfolio settings
portfolio:
  initial_capital: 100000
  currency: "USD"
  
  # Position sizing
  position_sizing:
    method: "equal_weight"  # Options: equal_weight, confidence_weighted, risk_parity, kelly, custom
    max_position_size: 0.1  # 10% max per position
    min_position_size: 0.01  # 1% min per position
    max_positions: 20  # Maximum concurrent positions
    
    # For confidence_weighted
    confidence_scaling: "linear"  # Options: linear, exponential, logarithmic
    
    # For risk_parity
    risk_lookback: 20  # Days for volatility calculation
    target_risk: 0.15  # 15% annualized
  
  # Trading constraints
  constraints:
    long_only: true
    allow_short: false
    max_short_exposure: 0.0  # Percentage of portfolio
    max_leverage: 1.0
    margin_requirement: 0.5  # For short positions
  
  # Rebalancing
  rebalancing:
    frequency: "daily"  # Options: daily, weekly, monthly, on_signal
    threshold: 0.05  # 5% deviation triggers rebalance
    method: "partial"  # Options: full, partial
    partial_adjustment: 0.5  # Adjust 50% of deviation

# Transaction costs
trading_costs:
  commission:
    type: "percentage"  # Options: percentage, fixed, tiered
    rate: 0.001  # 0.1% per trade
    minimum: 1.0  # Minimum $1 per trade
  
  slippage:
    model: "fixed"  # Options: fixed, volume_based, volatility_based
    rate: 0.0005  # 0.05% market impact
  
  # Tiered commission (alternative)
  # tiers:
  #   - max_value: 10000
  #     rate: 0.002
  #   - max_value: 50000
  #     rate: 0.001
  #   - max_value: .inf
  #     rate: 0.0005

# Risk management
risk_management:
  stop_loss:
    enabled: true
    type: "percentage"  # Options: percentage, atr_based, trailing
    value: 0.1  # 10% stop loss
  
  take_profit:
    enabled: true
    type: "percentage"
    value: 0.2  # 20% take profit
  
  trailing_stop:
    enabled: false
    distance: 0.05  # 5% trailing distance
  
  position_timeout:
    enabled: true
    max_holding_days: 60  # Force close after 60 days

# Execution simulation
execution:
  fill_model: "close"  # Options: close, open, vwap, custom
  delay: 0  # Days delay in execution (0 = same day)
  partial_fills: false  # Simulate partial order fills

# Benchmark comparison
benchmark:
  enabled: true
  ticker: "SPY"  # S&P 500 ETF
  start_weight: 1.0  # 100% invested

# Metrics to calculate
metrics:
  # Returns
  - "total_return"
  - "cagr"
  - "annualized_return"
  
  # Risk
  - "volatility"
  - "sharpe_ratio"
  - "sortino_ratio"
  - "calmar_ratio"
  - "max_drawdown"
  - "var_95"
  - "cvar_95"
  
  # Trade statistics
  - "win_rate"
  - "profit_factor"
  - "avg_win"
  - "avg_loss"
  - "win_loss_ratio"
  - "max_consecutive_wins"
  - "max_consecutive_losses"
  
  # Portfolio
  - "turnover"
  - "num_trades"
  - "avg_holding_period"
  - "exposure"

# Visualization
visualization:
  generate_plots: true
  output_dir: "results/backtest/plots"
  
  plots:
    - type: "equity_curve"
      compare_benchmark: true
      show_drawdown: true
      
    - type: "returns_distribution"
      bins: 50
      show_normal: true
      
    - type: "monthly_returns_heatmap"
      
    - type: "rolling_sharpe"
      window: 60
      
    - type: "position_heatmap"
      top_n: 20
      
    - type: "trade_analysis"
      include_pnl: true
      
    - type: "correlation_matrix"
      method: "pearson"
  
  # Interactive dashboard
  dashboard:
    enabled: true
    output_file: "results/backtest/dashboard.html"
    include_trade_log: true

# Reporting
reporting:
  generate_report: true
  format: "html"  # Options: html, pdf, markdown
  output_path: "results/backtest/report.html"
  
  sections:
    - "summary_statistics"
    - "risk_metrics"
    - "trade_analysis"
    - "period_analysis"
    - "position_analysis"
    - "comparison_to_benchmark"
  
  include_plots: true
  include_trade_log: false  # Can be large

# Data output
data_export:
  save_results: true
  export_trades: true
  export_positions: true
  export_metrics: true
  output_dir: "results/backtest/data"
  format: "parquet"  # Options: parquet, csv, json
```

---

## 5. Data Configuration

**Purpose:** Configure data sources and fetching.

**File:** `configs/data/data_config.yaml`

```yaml
schema_type: data

# Data sources
sources:
  primary:
    provider: "yfinance"
    api_key: null  # Not needed for yfinance
    rate_limit: 2000  # Requests per hour
    retry_attempts: 3
    retry_delay: 1  # seconds
  
  alternative:
    provider: "alpha_vantage"
    api_key: "${ALPHA_VANTAGE_API_KEY}"  # Environment variable
    rate_limit: 500
  
  fundamental:
    provider: "yahoo_financials"
    rate_limit: 1000

# Cache configuration
cache:
  enabled: true
  cache_dir: "data/cache"
  compression: "gzip"
  format: "parquet"  # Options: parquet, hdf5, csv
  
  # Cache invalidation
  max_age_days: 1  # Refresh daily data after 1 day
  incremental_update: true  # Only fetch new dates
  
  # Cache management
  max_cache_size_gb: 10
  cleanup_strategy: "lru"  # Least recently used

# Universe definition
universe:
  tickers:
    - "AAPL"
    - "GOOGL"
    - "MSFT"
    - "AMZN"
    - "TSLA"
    - "NVDA"
    - "META"
    - "JPM"
    - "V"
    - "WMT"
  
  # Or load from file
  ticker_file: "data/universes/sp500.txt"
  
  # Or use predefined universe
  predefined: "SP500"  # Options: SP500, NASDAQ100, DOW30, RUSSELL2000

# Date ranges
date_ranges:
  train:
    start: "2015-01-01"
    end: "2022-12-31"
  
  test:
    start: "2023-01-01"
    end: "2024-12-31"
  
  validation:
    start: "2024-01-01"
    end: "2024-06-30"

# Feature configuration
features:
  # Base OHLCV
  base:
    - "open"
    - "high"
    - "low"
    - "close"
    - "volume"
    - "adj_close"
  
  # Technical indicators
  technical:
    # Moving averages
    - "SMA_5"
    - "SMA_10"
    - "SMA_20"
    - "SMA_50"
    - "SMA_200"
    - "EMA_12"
    - "EMA_26"
    - "EMA_50"
    
    # Momentum
    - "RSI_14"
    - "ROC_20"
    - "MOM_10"
    - "MACD"
    - "MACD_signal"
    - "MACD_hist"
    
    # Volatility
    - "Volatility_20D"
    - "ATR_14"
    - "BB_upper_20"
    - "BB_middle_20"
    - "BB_lower_20"
    
    # Trend
    - "ADX_14"
    - "Plus_DI_14"
    - "Minus_DI_14"
    
    # Volume
    - "Volume_SMA_20"
    - "OBV"
    
    # Channels
    - "High_20D"
    - "Low_20D"
    
    # Statistical
    - "Z_Score_20"
  
  # Labels (for supervised learning)
  labels:
    - "Forward_Return_1D"
    - "Forward_Return_5D"
    - "Forward_Return_20D"
  
  # Feature groups (for easy selection)
  groups:
    momentum:
      - "RSI_14"
      - "ROC_20"
      - "MOM_10"
      - "MACD"
    
    trend:
      - "SMA_50"
      - "SMA_200"
      - "ADX_14"
      - "Plus_DI_14"
      - "Minus_DI_14"
    
    volatility:
      - "Volatility_20D"
      - "ATR_14"
      - "BB_upper_20"
      - "BB_lower_20"

# Data quality
quality_checks:
  remove_zero_volume: true
  remove_zero_price: true
  fill_method: "forward"  # Options: forward, backward, interpolate, drop
  max_missing_pct: 0.05  # Drop ticker if >5% missing
  
  # Outlier detection
  outlier_detection:
    enabled: true
    method: "iqr"  # Options: iqr, zscore, isolation_forest
    threshold: 3.0
    action: "clip"  # Options: clip, remove, flag

# Cross-validation setup
cross_validation:
  method: "random_chunks"  # Options: random_chunks, time_series_split, walk_forward
  
  random_chunks:
    stocks_per_chunk: 10
    train_test_ratio: 0.8
    seed: 42
  
  time_series_split:
    n_splits: 5
    gap_days: 0  # Gap between train and test
  
  walk_forward:
    train_window_days: 504  # 2 years
    test_window_days: 63    # 3 months
    step_days: 21           # Monthly steps

# Data preprocessing
preprocessing:
  normalize:
    enabled: true
    method: "zscore"  # Options: zscore, minmax, robust
    per_ticker: true
  
  scaling:
    features_to_scale:
      - "volume"
      - "Volume_SMA_20"
    method: "log"  # Options: log, sqrt, box-cox
  
  alignment:
    align_to_trading_days: true
    drop_weekends: true
    drop_holidays: true
    holiday_calendar: "NYSE"

# Performance
performance:
  parallel_fetching: true
  n_workers: 4
  chunk_size: 50  # Tickers per worker
  memory_limit_gb: 8
```

---

## 6. Complete Tuning Experiment Configuration

**Purpose:** Full hyperparameter tuning experiment setup.

**File:** `configs/experiments/macd_optimization.yaml`

```yaml
schema_type: experiment

# Experiment metadata
experiment:
  name: "macd_hyperparameter_optimization"
  description: "Optimize MACD model for SP500 universe"
  version: "1.0.0"
  author: "Your Name"
  date: "2024-01-15"
  tags: ["trend_following", "macd", "optimization"]

# Reference other configs
includes:
  - "configs/data/sp500_data.yaml"
  - "configs/tuning/macd_tuning.yaml"
  - "configs/backtest/standard_backtest.yaml"

# Experiment-specific data configuration
data:
  universe: "SP500_TOP100"  # Top 100 by market cap
  date_range:
    start: "2015-01-01"
    end: "2024-12-31"
  
  cross_validation:
    stocks_per_chunk: 15
    train_test_ratio: 0.8
    n_chunks: 10
    seed: 42

# Model configuration
model:
  base_config: "configs/models/macd_trend_follower.yaml"
  tuning_config: "configs/tuning/macd_tuning.yaml"

# Optimization objectives
optimization:
  primary_metric: "sharpe_ratio"
  
  multi_objective:
    metrics:
      - name: "sharpe_ratio"
        weight: 0.4
        direction: "maximize"
      
      - name: "max_drawdown"
        weight: 0.3
        direction: "minimize"
      
      - name: "win_rate"
        weight: 0.2
        direction: "maximize"
      
      - name: "turnover"
        weight: 0.1
        direction: "minimize"
  
  # Constraints
  constraints:
    min_sharpe: 0.5
    max_drawdown: 0.4
    min_trades: 50

# Tuning strategy
tuning:
  n_trials: 200
  timeout_hours: 12
  n_jobs: 8
  
  # Progressive tuning (optional)
  progressive:
    enabled: true
    stages:
      - name: "coarse_search"
        n_trials: 50
        sampler: "RandomSampler"
        hyperparameters: ["short_period", "long_period", "threshold"]
      
      - name: "fine_tuning"
        n_trials: 100
        sampler: "TPESampler"
        hyperparameters: "all"
        inherit_from: "coarse_search"
      
      - name: "final_optimization"
        n_trials: 50
        sampler: "CmaEsSampler"
        hyperparameters: ["threshold", "min_confidence"]

# Resource limits
resources:
  max_memory_gb: 16
  max_time_per_trial_minutes: 30
  checkpoint_frequency: 10  # Save every 10 trials

# Output configuration
output:
  results_dir: "results/experiments/macd_optimization"
  
  save:
    best_model: true
    study_object: true
    trial_history: true
    intermediate_results: true
  
  reports:
    - type: "optimization_history"
      format: "html"
    
    - type: "parameter_importance"
      format: "html"
    
    - type: "parallel_coordinate"
      format: "html"
    
    - type: "hyperparameter_heatmap"
      format: "html"
    
    - type: "summary_statistics"
      format: "markdown"
  
  visualization:
    plot_training_curves: true
    plot_validation_metrics: true
    compare_top_n_models: 5

# Notification (optional)
notifications:
  email:
    enabled: false
    recipients: ["your.email@example.com"]
    events: ["completion", "error", "milestone"]
  
  slack:
    enabled: false
    webhook_url: "${SLACK_WEBHOOK_URL}"
    channel: "#trading-experiments"
```

---

## 7. Feature Definition Schema

**Purpose:** Define custom features for the feature engine.

**File:** `configs/features/custom_features.yaml`

```yaml
schema_type: features

# Feature definitions
features:
  # Custom moving average
  custom_ma:
    base_name: "CustomMA"
    parameters:
      - name: "period"
        type: "int"
        required: true
      - name: "method"
        type: "str"
        default: "sma"
        choices: ["sma", "ema", "wma"]
    
    dependencies: ["close"]
    lookback_multiplier: 1.0
    
    computation:
      module: "feature_engine.custom"
      function: "compute_custom_ma"
    
    description: "Custom moving average with multiple methods"
    
    # Validation
    output_range: [0, null]
    output_type: "float"
  
  # Volatility regime
  volatility_regime:
    base_name: "VolRegime"
    parameters:
      - name: "period"
        type: "int"
        required: true
        default: 20
      - name: "threshold_low"
        type: "float"
        default: 0.1
      - name: "threshold_high"
        type: "float"
        default: 0.3
    
    dependencies: ["close", "Volatility_20D"]
    lookback_multiplier: 1.0
    
    computation:
      module: "feature_engine.volatility"
      function: "compute_volatility_regime"
    
    description: "Categorical volatility regime (low/medium/high)"
    output_type: "categorical"
    output_values: ["low", "medium", "high"]
  
  # Price momentum score
  momentum_composite:
    base_name: "MomentumScore"
    parameters:
      - name: "short_period"
        type: "int"
        default: 20
      - name: "medium_period"
        type: "int"
        default: 60
      - name: "long_period"
        type: "int"
        default: 120
    
    dependencies: ["close", "volume"]
    lookback_multiplier: 1.5
    
    computation:
      module: "feature_engine.momentum"
      function: "compute_momentum_composite"
    
    description: "Composite momentum score across multiple timeframes"
    output_range: [-1, 1]
    output_type: "float"

# Feature groups
feature_groups:
  basic_trend:
    description: "Basic trend-following indicators"
    features:
      - "SMA_50"
      - "SMA_200"
      - "EMA_20"
      - "MACD"
  
  advanced_momentum:
    description: "Advanced momentum indicators"
    features:
      - "RSI_14"
      - "RSI_28"
      - "ROC_20"
      - "MomentumScore_20_60_120"
  
  volatility_suite:
    description: "Volatility and risk indicators"
    features:
      - "Volatility_20D"
      - "ATR_14"
      - "BB_upper_20"
      - "BB_lower_20"
      - "VolRegime_20"

# Feature engineering pipelines
pipelines:
  trend_following:
    description: "Complete feature set for trend following"
    steps:
      - type: "derived_features"
        features:
          - "Forward_Return_1D"
          - "Forward_Return_5D"
      
      - type: "normalization"
        method: "zscore"
        per_ticker: true
  
  mean_reversion:
    description: "Feature set for mean reversion strategies"
    steps:
      - type: "base_features"
        features: ["close", "volume", "high", "low"]
      
      - type: "feature_group"
        group: "volatility_suite"
      
      - type: "custom_features"
        features:
          - "Z_Score_20"
          - "BB_percent_20"
          - "RSI_14"
      
      - type: "normalization"
        method: "robust"

# Validation rules
validation:
  check_nan: true
  check_inf: true
  check_range: true
  
  # Feature-specific rules
  rules:
    RSI_14:
      min: 0
      max: 100
    
    BB_percent_20:
      min: 0
      max: 1
    
    Volatility_20D:
      min: 0
      max: null
```

---

## 8. Metrics Configuration

**Purpose:** Define metrics for evaluation and optimization.

**File:** `configs/metrics/metrics_config.yaml`

```yaml
schema_type: metrics

# Metric definitions
metrics:
  # Return metrics
  total_return:
    category: "returns"
    description: "Total cumulative return"
    optimization_direction: "maximize"
    calculation_method: "portfolio_final_value / initial_capital - 1"
    requires: ["portfolio_values"]
    display_format: "percentage"
  
  cagr:
    category: "returns"
    description: "Compound Annual Growth Rate"
    optimization_direction: "maximize"
    calculation_method: "(final_value / initial_value) ^ (252 / n_days) - 1"
    requires: ["portfolio_values", "dates"]
    display_format: "percentage"
    annualized: true
  
  # Risk metrics
  sharpe_ratio:
    category: "risk_adjusted"
    description: "Risk-adjusted return (Sharpe Ratio)"
    optimization_direction: "maximize"
    calculation_method: "(mean_return - risk_free_rate) / std_return * sqrt(252)"
    requires: ["returns"]
    parameters:
      risk_free_rate: 0.02
      annualization_factor: 252
    display_format: "decimal"
    benchmark_threshold: 1.0
  
  sortino_ratio:
    category: "risk_adjusted"
    description: "Downside risk-adjusted return"
    optimization_direction: "maximize"
    calculation_method: "(mean_return - risk_free_rate) / downside_std * sqrt(252)"
    requires: ["returns"]
    parameters:
      risk_free_rate: 0.02
      target_return: 0.0
    display_format: "decimal"
  
  max_drawdown:
    category: "risk"
    description: "Maximum peak-to-trough decline"
    optimization_direction: "minimize"
    calculation_method: "max(peak_value - trough_value) / peak_value"
    requires: ["portfolio_values"]
    display_format: "percentage"
    warning_threshold: 0.2
  
  calmar_ratio:
    category: "risk_adjusted"
    description: "CAGR divided by max drawdown"
    optimization_direction: "maximize"
    calculation_method: "cagr / abs(max_drawdown)"
    requires: ["cagr", "max_drawdown"]
    display_format: "decimal"
  
  volatility:
    category: "risk"
    description: "Annualized volatility"
    optimization_direction: "minimize"
    calculation_method: "std(returns) * sqrt(252)"
    requires: ["returns"]
    display_format: "percentage"
    annualized: true
  
  # Trade statistics
  win_rate:
    category: "trade_statistics"
    description: "Percentage of profitable trades"
    optimization_direction: "maximize"
    calculation_method: "n_winning_trades / n_total_trades"
    requires: ["trades"]
    display_format: "percentage"
    benchmark_threshold: 0.5
  
  profit_factor:
    category: "trade_statistics"
    description: "Gross profit / gross loss"
    optimization_direction: "maximize"
    calculation_method: "sum(winning_trades) / abs(sum(losing_trades))"
    requires: ["trades"]
    display_format: "decimal"
    benchmark_threshold: 1.5
  
  avg_win:
    category: "trade_statistics"
    description: "Average winning trade"
    optimization_direction: "maximize"
    calculation_method: "mean(winning_trades)"
    requires: ["trades"]
    display_format: "currency"
  
  avg_loss:
    category: "trade_statistics"
    description: "Average losing trade"
    optimization_direction: "minimize"
    calculation_method: "mean(losing_trades)"
    requires: ["trades"]
    display_format: "currency"
  
  win_loss_ratio:
    category: "trade_statistics"
    description: "Average win / average loss"
    optimization_direction: "maximize"
    calculation_method: "avg_win / abs(avg_loss)"
    requires: ["avg_win", "avg_loss"]
    display_format: "decimal"
  
  # Portfolio metrics
  turnover:
    category: "portfolio"
    description: "Portfolio turnover rate"
    optimization_direction: "minimize"
    calculation_method: "sum(abs(position_changes)) / 2 / avg_portfolio_value"
    requires: ["positions", "portfolio_values"]
    display_format: "percentage"
    annualized: true
  
  num_trades:
    category: "portfolio"
    description: "Total number of trades"
    optimization_direction: null
    calculation_method: "count(trades)"
    requires: ["trades"]
    display_format: "integer"
  
  avg_holding_period:
    category: "portfolio"
    description: "Average days holding position"
    optimization_direction: null
    calculation_method: "mean(trade_durations)"
    requires: ["trades"]
    display_format: "integer"
  
  exposure:
    category: "portfolio"
    description: "Average market exposure"
    optimization_direction: null
    calculation_method: "mean(invested_capital / total_capital)"
    requires: ["positions", "portfolio_values"]
    display_format: "percentage"
  
  # Analytical metrics (for predictions)
  accuracy:
    category: "analytical"
    description: "Directional accuracy"
    optimization_direction: "maximize"
    calculation_method: "correct_predictions / total_predictions"
    requires: ["predictions", "actuals"]
    display_format: "percentage"
  
  precision:
    category: "analytical"
    description: "Positive prediction accuracy"
    optimization_direction: "maximize"
    calculation_method: "true_positives / (true_positives + false_positives)"
    requires: ["predictions", "actuals"]
    display_format: "percentage"
  
  recall:
    category: "analytical"
    description: "True positive rate"
    optimization_direction: "maximize"
    calculation_method: "true_positives / (true_positives + false_negatives)"
    requires: ["predictions", "actuals"]
    display_format: "percentage"
  
  f1_score:
    category: "analytical"
    description: "Harmonic mean of precision/recall"
    optimization_direction: "maximize"
    calculation_method: "2 * precision * recall / (precision + recall)"
    requires: ["precision", "recall"]
    display_format: "decimal"

# Metric groups
metric_groups:
  performance_summary:
    description: "Key performance metrics"
    metrics:
      - "total_return"
      - "cagr"
      - "sharpe_ratio"
      - "max_drawdown"
      - "win_rate"
  
  risk_analysis:
    description: "Risk and volatility metrics"
    metrics:
      - "volatility"
      - "max_drawdown"
      - "sortino_ratio"
      - "calmar_ratio"
      - "var_95"
      - "cvar_95"
  
  trade_quality:
    description: "Trade execution quality"
    metrics:
      - "win_rate"
      - "profit_factor"
      - "avg_win"
      - "avg_loss"
      - "win_loss_ratio"
      - "num_trades"
  
  optimization_default:
    description: "Default metrics for hyperparameter tuning"
    metrics:
      - "sharpe_ratio"
      - "max_drawdown"
      - "win_rate"
      - "turnover"

# Composite scoring
composite_scores:
  balanced_score:
    description: "Balanced performance score"
    components:
      - metric: "sharpe_ratio"
        weight: 0.4
        normalization: "zscore"
      
      - metric: "max_drawdown"
        weight: 0.3
        normalization: "minmax"
        inverse: true  # Lower is better
      
      - metric: "win_rate"
        weight: 0.2
        normalization: "minmax"
      
      - metric: "turnover"
        weight: 0.1
        normalization: "minmax"
        inverse: true
    
    aggregation: "weighted_sum"
  
  risk_adjusted_score:
    description: "Risk-focused scoring"
    components:
      - metric: "sharpe_ratio"
        weight: 0.5
      
      - metric: "sortino_ratio"
        weight: 0.3
      
      - metric: "calmar_ratio"
        weight: 0.2
    
    aggregation: "weighted_average"

# Benchmarking
benchmarks:
  buy_and_hold:
    description: "Buy and hold SPY"
    ticker: "SPY"
    rebalance: false
  
  equal_weight_rebalanced:
    description: "Equal weight rebalanced monthly"
    method: "equal_weight"
    rebalance_frequency: "monthly"
  
  market_neutral:
    description: "Dollar neutral long-short"
    long_weight: 0.5
    short_weight: 0.5

# Visualization preferences
visualization:
  default_plots:
    - "equity_curve"
    - "drawdown_chart"
    - "returns_distribution"
    - "rolling_sharpe"
  
  comparison_plots:
    - "metric_comparison_bar"
    - "risk_return_scatter"
    - "correlation_heatmap"
```

---

## 9. Meta-Model with Tunable Sub-Models

**Purpose:** Define meta-model system where sub-models can also be tuned.

**File:** `configs/engines/meta_tunable_system.yaml`

```yaml
schema_type: engine_tuning

# Engine configuration
engine:
  name: "adaptive_meta_system"
  description: "Meta-learner with tunable base models"

# Sub-model configurations with tuning
models:
  # Base Model 1 - Fixed parameters
  - name: "macd_baseline"
    type: "base"
    class: "MACDModel"
    tuning_mode: "fixed"
    
    parameters:
      short_period: 12
      long_period: 26
      signal_period: 9
      threshold: 0.02
  
  # Base Model 2 - Tunable parameters
  - name: "rsi_adaptive"
    type: "base"
    class: "RSIModel"
    tuning_mode: "tune"
    
    hyperparameters:
      period:
        type: "int"
        range: [10, 20]
        default: 14
      
      oversold:
        type: "int"
        range: [20, 40]
        default: 30
      
      overbought:
        type: "int"
        range: [60, 80]
        default: 70
  
  # Base Model 3 - Tunable with constraints
  - name: "bb_adaptive"
    type: "base"
    class: "BollingerBandModel"
    tuning_mode: "tune"
    
    hyperparameters:
      period:
        type: "categorical"
        values: [15, 20, 25]
        default: 20
      
      num_std:
        type: "float"
        range: [1.5, 3.0]
        step: 0.1
        default: 2.0
    
    constraints:
      # Ensure period is less than training window
      - "period < training_history / 10"
  
  # Meta Model - Tunable aggregation
  - name: "ensemble_meta"
    type: "meta"
    class: "EnsembleModel"
    dependencies: ["macd_baseline", "rsi_adaptive", "bb_adaptive"]
    tuning_mode: "tune"
    
    hyperparameters:
      aggregation_method:
        type: "categorical"
        values: ["simple_average", "weighted_vote", "stacking"]
        default: "weighted_vote"
      
      confidence_threshold:
        type: "float"
        range: [0.3, 0.7]
        step: 0.05
        default: 0.5
      
      # Model weights (only for weighted_vote)
      model_weights:
        type: "dirichlet"  # Special type for weight distribution
        models: ["macd_baseline", "rsi_adaptive", "bb_adaptive"]
        constraint: "sum_to_one"

# Tuning strategy
tuning:
  # Hierarchical tuning
  strategy: "hierarchical"  # Options: hierarchical, simultaneous, sequential
  
  hierarchical:
    # Stage 1: Tune base models independently
    - stage: "base_models"
      models: ["rsi_adaptive", "bb_adaptive"]
      n_trials: 50
      metric: "sharpe_ratio"
    
    # Stage 2: Tune meta model with best base models
    - stage: "meta_model"
      models: ["ensemble_meta"]
      n_trials: 100
      metric: "composite_score"
      freeze_submodels: true  # Use best params from stage 1
  
  # Alternative: Simultaneous tuning
  simultaneous:
    n_trials: 200
    metric: "sharpe_ratio"
    # Tunes all models together (larger search space)
  
  # Alternative: Sequential tuning
  sequential:
    order: ["rsi_adaptive", "bb_adaptive", "ensemble_meta"]
    n_trials_per_model: 50
    carry_forward: true  # Use best from previous

# Search space complexity
complexity:
  total_hyperparameters: 8
  categorical_dims: 2
  continuous_dims: 4
  discrete_dims: 2
  estimated_combinations: "~10^6"

# Resource allocation
resources:
  max_trials_parallel: 4
  time_budget_hours: 24
  early_stopping:
    patience: 20  # Stop if no improvement for 20 trials
    min_improvement: 0.01
```

---

## 10. Complete System Configuration

**Purpose:** Top-level configuration that ties everything together.

**File:** `configs/system/production_system.yaml`

```yaml
schema_type: system

# System identification
system:
  name: "production_trading_system"
  version: "1.0.0"
  environment: "production"  # Options: development, testing, production
  deployment_date: "2024-01-15"

# Component configurations (references)
components:
  config_manager:
    config_dir: "configs"
    validate_on_load: true
    cache_configs: true
  
  data_module:
    config: "configs/data/data_config.yaml"
    cache_enabled: true
    parallel_fetching: true
  
  feature_engine:
    config: "configs/features/custom_features.yaml"
    cache_features: true
    lazy_computation: true
  
  model_engine:
    config: "configs/engines/meta_learner_engine.yaml"
    parallel_execution: true
    checkpoint_frequency: 100  # Save every 100 predictions
  
  backtest_engine:
    config: "configs/backtest/standard_backtest.yaml"
    save_intermediate: true
  
  hyperparameter_tuner:
    config: "configs/tuning/macd_tuning.yaml"
    parallel_trials: true
    n_jobs: 8
  
  metrics_calculator:
    config: "configs/metrics/metrics_config.yaml"

# Global settings
settings:
  # Logging
  logging:
    level: "INFO"  # Options: DEBUG, INFO, WARNING, ERROR
    format: "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    handlers:
      - type: "file"
        filename: "logs/system.log"
        rotation: "daily"
        retention_days: 30
      
      - type: "console"
        level: "INFO"
  
  # Paths
  paths:
    data_dir: "data"
    models_dir: "models"
    results_dir: "results"
    logs_dir: "logs"
    cache_dir: "cache"
    temp_dir: "temp"
  
  # Performance
  performance:
    n_workers: 8
    max_memory_gb: 16
    use_gpu: false
    gpu_device: 0
  
  # Reproducibility
  reproducibility:
    seed: 42
    deterministic: true
  
  # Monitoring
  monitoring:
    enabled: true
    metrics_interval: 60  # seconds
    health_check_interval: 300
    
    alerts:
      - type: "memory_usage"
        threshold: 0.9
        action: "log_warning"
      
      - type: "error_rate"
        threshold: 0.1
        action: "send_notification"

# Execution modes
execution_modes:
  # Training mode
  training:
    enabled: true
    schedule: "weekly"  # Options: daily, weekly, monthly, custom
    custom_schedule: "0 2 * * 0"  # Cron format: Sunday 2 AM
    
    workflow:
      - step: "fetch_data"
        config: "data_module"
      
      - step: "compute_features"
        config: "feature_engine"
      
      - step: "train_models"
        config: "model_engine"
      
      - step: "save_models"
        checkpoint: true
      
      - step: "generate_report"
        output: "results/training/report.html"
  
  # Backtesting mode
  backtesting:
    enabled: true
    on_demand: true
    
    workflow:
      - step: "load_models"
        source: "models/saved_states"
      
      - step: "fetch_data"
        config: "data_module"
      
      - step: "run_backtest"
        config: "backtest_engine"
      
      - step: "calculate_metrics"
        config: "metrics_calculator"
      
      - step: "generate_report"
        output: "results/backtest/report.html"
  
  # Hyperparameter tuning mode
  tuning:
    enabled: false  # Manual trigger only
    
    workflow:
      - step: "prepare_data_chunks"
        config: "data_module"
      
      - step: "run_optimization"
        config: "hyperparameter_tuner"
      
      - step: "evaluate_best_model"
        config: "backtest_engine"
      
      - step: "save_best_config"
        output: "configs/models/optimized_model.yaml"
      
      - step: "generate_tuning_report"
        output: "results/tuning/report.html"
  
  # Paper trading mode (future)
  paper_trading:
    enabled: false
    
    broker:
      platform: "alpaca"
      api_key: "${ALPACA_API_KEY}"
      api_secret: "${ALPACA_API_SECRET}"
      base_url: "https://paper-api.alpaca.markets"
    
    execution:
      frequency: "daily"
      time: "09:35"  # 5 min after market open
      
      workflow:
        - step: "fetch_latest_data"
        - step: "generate_predictions"
        - step: "calculate_positions"
        - step: "execute_trades"
        - step: "log_performance"
  
  # Live trading mode (future)
  live_trading:
    enabled: false
    
    safety:
      max_daily_trades: 50
      max_position_size: 10000  # USD
      max_daily_loss: 1000  # USD
      circuit_breaker:
        enabled: true
        drawdown_threshold: 0.05  # 5% daily drawdown
        action: "halt_trading"

# Integration hooks
integrations:
  # Database
  database:
    enabled: false
    type: "postgresql"
    host: "localhost"
    port: 5432
    database: "trading_system"
    user: "${DB_USER}"
    password: "${DB_PASSWORD}"
    
    tables:
      - "models"
      - "predictions"
      - "trades"
      - "performance_metrics"
  
  # Message queue
  message_queue:
    enabled: false
    type: "rabbitmq"
    host: "localhost"
    port: 5672
  
  # Cloud storage
  cloud_storage:
    enabled: false
    provider: "s3"
    bucket: "trading-system-backups"
    region: "us-east-1"
  
  # Monitoring services
  monitoring_service:
    enabled: false
    provider: "datadog"
    api_key: "${DATADOG_API_KEY}"

# Disaster recovery
disaster_recovery:
  backup:
    enabled: true
    frequency: "daily"
    retention_days: 30
    
    targets:
      - type: "models"
        path: "models/saved_states"
      
      - type: "configs"
        path: "configs"
      
      - type: "results"
        path: "results"
        retention_days: 90
  
  restore:
    source: "backups"
    strategy: "latest"  # Options: latest, date_specific, version_specific
```

---

## 11. JSON Schema Validation Files

**Purpose:** Formal schema validation using JSON Schema.

**File:** `schemas/model_schema.json`

```json
{
  "$schema": "http://json-schema.org/draft-07/schema#",
  "title": "Model Configuration Schema",
  "type": "object",
  "required": ["schema_type", "name", "type", "class", "parameters"],
  "properties": {
    "schema_type": {
      "type": "string",
      "const": "model"
    },
    "name": {
      "type": "string",
      "pattern": "^[a-z0-9_]+$"
    },
    "version": {
      "type": "string",
      "pattern": "^[0-9]+\\.[0-9]+\\.[0-9]+$"
    },
    "description": {
      "type": "string"
    },
    "type": {
      "type": "string",
      "enum": ["base", "auxiliary", "meta"]
    },
    "category": {
      "type": "string",
      "enum": ["trend_following", "mean_reversion", "volatility", "regime", "ensemble", "stacked"]
    },
    "class": {
      "type": "string"
    },
    "module": {
      "type": "string"
    },
    "lookback_history": {
      "type": "integer",
      "minimum": 1,
      "maximum": 1000
    },
    "training_history": {
      "type": "integer",
      "minimum": 1,
      "maximum": 10000
    },
    "retrain_frequency": {
      "type": "integer",
      "minimum": 1,
      "maximum": 252
    },
    "warm_start": {
      "type": "boolean"
    },
    "save_path": {
      "type": "string"
    },
    "parameters": {
      "type": "object"
    },
    "required_features": {
      "type": "array",
      "items": {
        "type": "string"
      },
      "minItems": 1
    },
    "auxiliary_dependencies": {
      "type": "array",
      "items": {
        "type": "string"
      }
    }
  }
}
```

This completes the comprehensive YAML schema specifications. The schemas cover:

1. **Model Instance** - Production-ready models with fixed parameters
2. **Hyperparameter Tuning** - Optimization configurations with search spaces
3. **Model Engine** - Multi-model systems with dependencies
4. **Backtest** - Trading simulation parameters
5. **Data** - Data fetching and feature specifications
6. **Experiments** - Complete tuning experiments
7. **Features** - Custom feature definitions
8. **Metrics** - Evaluation metrics configuration
9. **Meta-Model Tuning** - Complex nested model optimization
10. **System** - Complete production system configuration
11. **JSON Schema** - Formal validation schemas

Would you like me to:
1. Create example implementation code for any specific model classes?
2. Add more example configurations for specific strategies?
3. Create utility scripts for config validation and testing?
4. Design the CLI interface for running experiments?base_features"
        features: ["close", "volume"]
      
      - type: "feature_group"
        group: "basic_trend"
      
      - type: "feature_group"
        group: "advanced_momentum"
      
      - type: "