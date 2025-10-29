# Quantitative Trading Framework - Architecture Documentation

## 1. Overall Architecture

### 1.1 Design Philosophy

**Core Principles:**
- **Modularity**: Each module has clear boundaries and responsibilities with well-defined interfaces
- **Configurability**: All components configurable via YAML with sensible defaults
- **Vectorization**: Efficient batch processing of multiple stocks simultaneously
- **Extensibility**: Easy to add new models, features, and metrics without core changes
- **Reproducibility**: Deterministic behavior with seed control for testing and validation
- **Self-Correction**: Models automatically retrain when predictions fall outside valid windows

**Data Flow Architecture:**
```
Config (YAML) → Data Module → Feature Engine → Model Engine → Backtest → Results
                                                    ↓
                                            Hyperparameter Tuner
                                                    ↓
                                            Optimized Models
```

### 1.2 Module Interaction Map

**Dependency Hierarchy:**
1. **Foundation Layer**: Config, Data, Utils
2. **Processing Layer**: Feature Engine, Model Base Classes
3. **Model Layer**: Base Models, Auxiliary Models, Meta Models
4. **Orchestration Layer**: Model Engine, Portfolio Manager
5. **Evaluation Layer**: Backtest, Metrics
6. **Optimization Layer**: Hyperparameter Tuner
7. **Execution Layer**: Trading Interface (future)

### 1.3 Key Abstractions

**Universal Data Format:**
- All data passed as pandas DataFrames with MultiIndex (date, ticker)
- Predictions: DataFrame with columns ['signal', 'confidence'] per ticker
- Features: DataFrame with feature columns, indexed by (date, ticker)

**Model Interface Contract:**
```python
predict(data: pd.DataFrame, date: datetime, allow_retrain: bool) -> pd.DataFrame
train(data: pd.DataFrame, start_date: datetime, end_date: datetime) -> None
get_config() -> dict
get_hyperparameter_space() -> dict
```

---

## 2. Module Specifications

### 2.1 Config Module

**Scope:** Centralized configuration management and validation

**Responsibilities:**
- Load and validate YAML configuration files
- Provide schema validation for all module configs
- Manage environment-specific settings (paths, API keys)
- Version control for config files

**Key Functions:**
```python
load_config(config_path: str) -> ConfigObject
validate_config(config: dict, schema: str) -> bool
get_model_config(model_name: str) -> dict
get_hyperparameter_config(model_name: str) -> dict
save_config(config: dict, output_path: str) -> None
```

**Configuration Types:**
1. **Model Instance Config** - Single model with fixed parameters
2. **Hyperparameter Tuning Config** - Model with tunable parameter ranges
3. **Engine Config** - Collection of models with dependencies
4. **Backtest Config** - Testing parameters and metrics
5. **Data Config** - Data sources and feature specifications

**Testing:**
- Unit tests for YAML parsing and validation
- Schema validation tests for all config types
- Invalid config rejection tests

---

### 2.2 Data Module

**Scope:** Data acquisition, caching, and chunk generation

**Responsibilities:**
- Fetch raw financial data from external sources
- Cache data locally to minimize API calls
- Generate training/testing data splits
- Handle missing data and data quality issues

**Key Functions:**
```python
# Core data fetching
fetch(tickers: List[str], start_date: datetime, end_date: datetime, 
      features: List[str]) -> pd.DataFrame

# Chunked data for cross-validation
fetch_chunks(tickers: List[str], stocks_per_chunk: int, start_date: datetime,
             end_date: datetime, train_test_ratio: float, features: List[str],
             seed: Optional[int]) -> Tuple[List[pd.DataFrame], List[pd.DataFrame]]

# Data validation
validate_data(data: pd.DataFrame) -> Tuple[bool, List[str]]

# Cache management
clear_cache(tickers: Optional[List[str]], date_range: Optional[Tuple]) -> None
get_cache_stats() -> dict
```

**Sub-components:**

**2.2.1 Data Fetcher (`data_fetcher.py`)**
- Abstracts yfinance or equivalent APIs
- Handles rate limiting and retries
- Supports multiple data sources
- Returns standardized OHLCV data

**2.2.2 Data Cache (`data_cache.py`)**
- Local storage for fetched data (HDF5 or Parquet)
- Incremental updates (fetch only new dates)
- Cache invalidation strategies
- Compression for storage efficiency

**2.2.3 Chunk Generator (`chunk_generator.py`)**
- Deterministic random splitting based on seed
- Balanced chunk creation (equal-sized bins)
- Null padding for incomplete chunks
- Maintains temporal ordering within chunks

**Testing:**
- Mock API responses for data fetcher
- Cache read/write integrity tests
- Chunk balancing and determinism tests
- Edge cases: single stock, odd numbers, missing data

---

### 2.3 Feature Engine Module

**Scope:** Feature calculation and management

**Responsibilities:**
- Calculate technical indicators on-demand
- Cache computed features
- Handle parameterized features (e.g., SMA{N})
- Vectorized computation for efficiency
- Feature dependency resolution

**Key Functions:**
```python
# Feature computation
compute_features(data: pd.DataFrame, feature_list: List[str]) -> pd.DataFrame

# Feature registration
register_feature(name: str, compute_fn: Callable, dependencies: List[str]) -> None

# Feature parsing
parse_feature_name(feature_str: str) -> Tuple[str, dict]  # "SMA_20" → ("SMA", {"period": 20})

# Feature validation
get_required_lookback(feature_list: List[str]) -> int
validate_feature_list(features: List[str]) -> Tuple[bool, List[str]]
```

**Supported Feature Categories:**

1. **Moving Averages:** SMA_{N}, EMA_{N}, WMA_{N}
2. **Momentum:** RSI_{N}, ROC_{N}, MOM_{N}, MACD
3. **Volatility:** Volatility_{N}D, ATR_{N}, BB_upper_{N}, BB_lower_{N}, BB_middle_{N}
4. **Trend:** ADX_{N}, Plus_DI_{N}, Minus_DI_{N}, Aroon_{N}
5. **Channels:** High_{N}D, Low_{N}D, Donchian_{N}
6. **Volume:** Volume_SMA_{N}, Volume_Ratio_{N}, OBV
7. **Statistical:** Z_Score_{N}, Skewness_{N}, Kurtosis_{N}
8. **Price Patterns:** Forward_Return_{N}D (for labels)

**Feature Configuration:**
```yaml
features:
  SMA:
    base_name: "SMA"
    parameters: ["period"]
    dependencies: ["close"]
    lookback_multiplier: 1.0
    description: "Simple Moving Average"
```

**Testing:**
- Correctness tests against known values (TA-Lib comparison)
- Vectorization performance benchmarks
- Feature dependency resolution tests
- Parameter parsing tests

---

### 2.4 Model Module

**Scope:** Model implementations and base abstractions

**Responsibilities:**
- Provide base classes for all model types
- Implement specific model algorithms
- Handle training and prediction workflows
- Manage model state and retraining logic
- Track valid training windows

**Architecture:**

```
ModelBase (Abstract)
├── BaseModel (Abstract)
│   ├── TrendFollowingModel
│   │   ├── MovingAverageCrossover
│   │   ├── MACDModel
│   │   └── BreakoutModel
│   └── MeanReversionModel
│       ├── RSIModel
│       ├── BollingerBandModel
│       └── PairsTradingModel
├── AuxiliaryModel (Abstract)
│   ├── VolatilityModel
│   ├── RegimeDetectionModel
│   └── SentimentModel
└── MetaModel (Abstract)
    ├── EnsembleModel
    ├── StackedModel
    └── RLMetaModel
```

**Base Class Interface:**

```python
class ModelBase(ABC):
    """Abstract base for all models"""
    
    # Core interface
    @abstractmethod
    def train(self, data: pd.DataFrame, start_date: datetime, 
              end_date: datetime, **kwargs) -> None
    
    @abstractmethod
    def predict(self, data: pd.DataFrame, date: datetime, 
                allow_retrain: bool = True) -> pd.DataFrame
    
    # Configuration
    @abstractmethod
    def get_config(self) -> dict
    
    @abstractmethod
    def get_hyperparameter_space(self) -> dict
    
    # State management
    def save_state(self, path: str) -> None
    def load_state(self, path: str) -> None
    
    # Properties
    @property
    def lookback_history(self) -> int
    
    @property
    def training_history(self) -> int
    
    @property
    def retrain_frequency(self) -> int  # days
    
    @property
    def valid_training_window(self) -> Tuple[datetime, datetime]
    
    # Internal helpers
    def _check_retrain_needed(self, date: datetime) -> bool
    def _validate_data(self, data: pd.DataFrame) -> None
```

**Key Functions (Module Level):**
```python
# Model factory
create_model(model_type: str, config: dict) -> ModelBase

# Model registry
register_model_class(name: str, model_class: Type[ModelBase]) -> None
list_available_models() -> List[str]

# Model I/O
save_model(model: ModelBase, path: str) -> None
load_model(path: str) -> ModelBase
```

**Model Types Specification:**

**2.4.1 Base Models**
- Input: Financial features (OHLCV + technical indicators)
- Optional Input: Auxiliary predictions (regime, volatility)
- Output: (signal, confidence) per stock
- Signal: {-1, 0, 1} for sell/hold/buy
- Confidence: [0, 1] prediction certainty

**2.4.2 Auxiliary Models**
- Input: Financial features
- Output: Auxiliary predictions (regime, volatility, etc.)
- Format: Single value or categorical per stock per date
- Used as features for Base and Meta models

**2.4.3 Meta Models**
- Input: Predictions from Base/Auxiliary models
- Output: (signal, confidence) per stock
- Learns from historical prediction performance
- Can implement ensemble strategies

**Model Standardization Requirements:**
1. All models accept same data format (MultiIndex DataFrame)
2. All models produce same output format
3. All models handle multiple stocks in parallel
4. All models track their own training state
5. All models support warm-start from saved state

**Testing:**
- Unit tests for each model implementation
- Interface compliance tests
- Retraining logic tests
- Multi-stock parallel processing tests
- Edge cases: insufficient data, missing features

---

### 2.5 Model Engine Module

**Scope:** Orchestrate multiple models and manage dependencies

**Responsibilities:**
- Coordinate prediction flow across model dependencies
- Cache predictions for meta-models
- Handle parallel execution where possible
- Manage prediction storage for later evaluation
- Automatic dependency resolution

**Key Functions:**
```python
# Engine initialization
class ModelEngine:
    def __init__(self, config: dict):
        """Initialize with model dependency graph"""
    
    # Prediction orchestration
    def predict(self, data: pd.DataFrame, date: datetime, 
                allow_retrain: bool = True) -> Dict[str, pd.DataFrame]
    
    # Training orchestration
    def train(self, data: pd.DataFrame, start_date: datetime, 
              end_date: datetime) -> None
    
    # Batch prediction with caching
    def predict_sequence(self, data: pd.DataFrame, dates: List[datetime],
                        cache_predictions: bool = True) -> Dict[str, pd.DataFrame]
    
    # Model management
    def add_model(self, name: str, model: ModelBase, dependencies: List[str]) -> None
    def remove_model(self, name: str) -> None
    def get_model(self, name: str) -> ModelBase
    
    # Dependency graph
    def get_execution_order(self) -> List[str]
    def visualize_dependency_graph(self, output_path: str) -> None
    
    # State management
    def save_engine_state(self, path: str) -> None
    def load_engine_state(self, path: str) -> None
```

**Engine Configuration:**
```yaml
model_engine:
  models:
    - name: "volatility_predictor"
      type: "AuxiliaryModel"
      class: "GARCHModel"
      dependencies: []
      config: {...}
    
    - name: "trend_follower"
      type: "BaseModel"
      class: "MACDModel"
      dependencies: ["volatility_predictor"]
      config: {...}
    
    - name: "meta_ensemble"
      type: "MetaModel"
      class: "StackedModel"
      dependencies: ["trend_follower", "mean_reversion", ...]
      config: {...}
```

**Prediction Cache Structure:**
```python
{
    'model_name': {
        datetime(2024, 1, 1): pd.DataFrame,  # predictions for that date
        datetime(2024, 1, 2): pd.DataFrame,
        ...
    }
}
```

**Testing:**
- Dependency resolution tests
- Circular dependency detection
- Prediction caching tests
- Parallel execution tests
- State persistence tests

---

### 2.6 Metrics Module

**Scope:** Centralized evaluation metrics for all modules

**Responsibilities:**
- Calculate analytical, empirical, and financial metrics
- Provide consistent metric computation across Backtest and Tuner
- Support both single-value and time-series metrics
- Handle multi-objective optimization

**Key Functions:**
```python
# Metric calculation
calculate_metric(name: str, predictions: pd.DataFrame, 
                 actuals: pd.DataFrame, **kwargs) -> Union[float, pd.Series]

calculate_metrics(metric_list: List[str], predictions: pd.DataFrame,
                  actuals: pd.DataFrame, **kwargs) -> dict

# Metric registration
register_metric(name: str, compute_fn: Callable, 
                metric_type: str, optimization_direction: str) -> None

# Metric properties
get_metric_info(name: str) -> dict
list_available_metrics() -> List[str]
```

**Metric Categories:**

**Analytical Metrics** (Model Quality):
- `accuracy`: Directional accuracy
- `precision`: Positive prediction accuracy
- `recall`: True positive rate
- `f1_score`: Harmonic mean of precision/recall
- `mcc`: Matthews Correlation Coefficient
- `log_loss`: Logarithmic loss
- `brier_score`: Calibration metric for confidence

**Empirical Metrics** (Prediction Quality):
- `sharpe_ratio`: Risk-adjusted return
- `sortino_ratio`: Downside risk-adjusted return
- `information_ratio`: Excess return vs benchmark
- `hit_rate`: Percentage of profitable trades
- `win_loss_ratio`: Average win / average loss
- `profit_factor`: Gross profit / gross loss

**Financial Metrics** (Portfolio Performance):
- `total_return`: Cumulative return
- `cagr`: Compound annual growth rate
- `max_drawdown`: Maximum peak-to-trough decline
- `calmar_ratio`: CAGR / max drawdown
- `omega_ratio`: Probability-weighted gains/losses
- `var_95`: Value at Risk (95th percentile)
- `cvar_95`: Conditional VaR
- `turnover`: Portfolio turnover rate
- `win_rate`: Percentage of winning trades
- `avg_trade_duration`: Average holding period

**Risk Metrics:**
- `volatility`: Standard deviation of returns
- `downside_deviation`: Downside volatility
- `beta`: Market correlation
- `max_consecutive_losses`: Longest losing streak

**Metric Configuration:**
```yaml
metrics:
  sharpe_ratio:
    type: "financial"
    optimization: "maximize"
    parameters:
      risk_free_rate: 0.02
      annualization_factor: 252
    
  max_drawdown:
    type: "financial"
    optimization: "minimize"
    parameters: {}
```

**Multi-Objective Optimization Support:**
```python
def calculate_composite_score(metrics: dict, weights: dict, 
                              objectives: dict) -> float:
    """
    Combine multiple metrics into single score
    
    objectives: {'sharpe_ratio': 'maximize', 'max_drawdown': 'minimize'}
    weights: {'sharpe_ratio': 0.7, 'max_drawdown': 0.3}
    """
```

**Testing:**
- Metric calculation correctness tests
- Edge case handling (zero trades, all losses)
- Performance benchmarks
- Multi-objective score calculation tests

---

### 2.7 Backtest Module

**Scope:** Simulate trading strategies and evaluate performance

**Responsibilities:**
- Execute trading simulations with realistic constraints
- Track portfolio state over time
- Calculate transaction costs and slippage
- Generate performance reports and visualizations
- Support both long-only and long-short strategies

**Key Functions:**
```python
# Main backtest interface
class Backtester:
    def __init__(self, config: dict):
        """Initialize with backtest parameters"""
    
    # Run backtest
    def run(self, model: ModelBase, data: pd.DataFrame, 
            start_date: datetime, end_date: datetime) -> BacktestResult
    
    # Engine backtest
    def run_engine(self, engine: ModelEngine, data: pd.DataFrame,
                   start_date: datetime, end_date: datetime) -> BacktestResult
    
    # Position management
    def _execute_signals(self, signals: pd.DataFrame, date: datetime, 
                        portfolio: Portfolio) -> List[Trade]
    
    # Portfolio simulation
    def _update_portfolio(self, portfolio: Portfolio, 
                         market_data: pd.DataFrame, date: datetime) -> None

# Result object
class BacktestResult:
    def get_metrics(self, metric_list: List[str]) -> dict
    def get_trades(self) -> pd.DataFrame
    def get_portfolio_history(self) -> pd.DataFrame
    def get_positions_history(self) -> pd.DataFrame
    
    # Visualization
    def plot_equity_curve(self, output_path: str, **kwargs) -> None
    def plot_drawdown(self, output_path: str, **kwargs) -> None
    def plot_returns_distribution(self, output_path: str, **kwargs) -> None
    def plot_position_heatmap(self, output_path: str, **kwargs) -> None
    def plot_trade_analysis(self, output_path: str, **kwargs) -> None
    
    # Comparison
    def compare_with_benchmark(self, benchmark_returns: pd.Series) -> dict
    
    # Export
    def to_html(self, output_path: str) -> None
    def to_json(self, output_path: str) -> None
```

**Portfolio Configuration:**
```yaml
backtest:
  initial_capital: 100000
  position_sizing:
    method: "equal_weight"  # or "confidence_weighted", "risk_parity"
    max_position_size: 0.1  # 10% of portfolio
    min_position_size: 0.01  # 1% of portfolio
  
  trading_costs:
    commission: 0.001  # 0.1% per trade
    slippage: 0.0005   # 0.05% market impact
  
  constraints:
    long_only: false
    max_short_exposure: 0.5  # 50% of portfolio value
    max_leverage: 2.0
    max_positions: 20
  
  rebalancing:
    frequency: "daily"  # or "weekly", "monthly"
    threshold: 0.05  # 5% deviation to trigger rebalance
```

**Position Sizing Strategies:**
1. **Equal Weight**: Divide capital equally
2. **Confidence Weighted**: Size by model confidence
3. **Risk Parity**: Size by volatility/risk
4. **Kelly Criterion**: Optimal bet sizing
5. **Custom**: User-defined function

**Visualization Suite:**
```python
# Multi-model comparison
compare_models(results: List[BacktestResult], names: List[str], 
               output_path: str) -> None

# Performance dashboard
create_dashboard(result: BacktestResult, output_path: str) -> None

# Interactive plots (Plotly)
create_interactive_report(result: BacktestResult, output_path: str) -> None
```

**Testing:**
- Position sizing correctness
- Transaction cost application
- Portfolio constraint enforcement
- Rebalancing logic
- Long-short mechanics
- Edge cases: insufficient capital, extreme volatility

---

### 2.8 Hyperparameter Tuner Module

**Scope:** Optimize model hyperparameters

**Responsibilities:**
- Define search spaces from model configs
- Execute optimization strategies (Optuna)
- Evaluate candidates on train/test splits
- Track optimization history
- Implement early stopping
- Generate optimization reports

**Key Functions:**
```python
# Main tuner interface
class HyperparameterTuner:
    def __init__(self, config: dict):
        """Initialize with tuning configuration"""
    
    # Optimization
    def tune(self, model_class: Type[ModelBase], data_chunks: Tuple[List, List],
             base_config: dict, n_trials: int, metric: str) -> dict
    
    # Multi-objective tuning
    def tune_multiobjective(self, model_class: Type[ModelBase], 
                           data_chunks: Tuple[List, List], base_config: dict,
                           n_trials: int, metrics: List[str], 
                           weights: dict) -> dict
    
    # Engine tuning (more complex)
    def tune_engine(self, engine_config: dict, data_chunks: Tuple[List, List],
                   n_trials: int, metric: str) -> dict
    
    # Early stopping
    def _check_early_stopping(self, study: optuna.Study, 
                             trial: optuna.Trial) -> bool
    
    # Visualization
    def plot_optimization_history(self, study: optuna.Study, 
                                 output_path: str) -> None
    def plot_parameter_importance(self, study: optuna.Study,
                                  output_path: str) -> None
    def plot_parallel_coordinate(self, study: optuna.Study,
                                output_path: str) -> None

# Tuning result
class TuningResult:
    best_params: dict
    best_score: float
    study: optuna.Study
    training_metrics: pd.DataFrame
    testing_metrics: pd.DataFrame
    
    def get_best_config(self) -> dict
    def save(self, output_path: str) -> None
    def to_html_report(self, output_path: str) -> None
```

**Hyperparameter Space Definition:**
```yaml
hyperparameters:
  short_period:
    type: "categorical"
    values: [5, 10, 15, 20, 30]
    default: 20
    group: "signal"
    tuning_priority: "high"
    affects_features: true
    feature_template: ["EMA_{value}"]
  
  long_period:
    type: "int"
    range: [30, 100]
    step: 10
    default: 50
    group: "signal"
    tuning_priority: "high"
    affects_features: true
    feature_template: ["EMA_{value}"]
  
  learning_rate:
    type: "float"
    range: [0.0001, 0.1]
    log: true  # log-scale sampling
    default: 0.001
    group: "training"
    tuning_priority: "medium"
  
  model_type:
    type: "categorical"
    values: ["lstm", "gru", "transformer"]
    default: "lstm"
    group: "architecture"
    tuning_priority: "low"
```

**Tuning Workflow:**
```python
def tune_workflow(tuner: HyperparameterTuner, 
                  model_class: Type[ModelBase],
                  config: dict) -> TuningResult:
    """
    1. Load data chunks from Data module
    2. For each trial:
       a. Sample hyperparameters
       b. Create model with sampled params
       c. For each training chunk:
          - Warm up models with initial data
          - Step through time series sequentially
          - Check early stopping conditions
          - Calculate chunk metrics
       d. Evaluate on test chunks
       e. Report metric to optimizer
    3. Return best parameters and visualizations
    """
```

**Early Stopping Conditions:**
1. **Null Prediction Rate** > threshold (model not trading)
2. **Performance vs Baseline** < threshold (underperforming buy-hold)
3. **Consecutive Losses** > threshold
4. **Insufficient Trades** < minimum required
5. **Sharpe Ratio** < threshold

**Testing:**
- Hyperparameter space sampling
- Multi-objective optimization
- Early stopping logic
- Reproducibility with seeds
- Edge cases: single parameter, all categorical

---

### 2.9 Utils Module

**Scope:** Common utilities and helpers

**Responsibilities:**
- Date handling and calendar management
- Logging and debugging tools
- File I/O helpers
- Parallel processing utilities
- Validation functions

**Key Functions:**
```python
# Date utilities
get_trading_days(start: datetime, end: datetime) -> List[datetime]
align_to_trading_day(date: datetime, direction: str) -> datetime

# Logging
setup_logger(name: str, level: str, output_path: str) -> logging.Logger
log_performance(metrics: dict, logger: logging.Logger) -> None

# Parallel processing
parallel_apply(func: Callable, items: List, n_workers: int) -> List

# Validation
validate_tickers(tickers: List[str]) -> Tuple[bool, List[str]]
validate_date_range(start: datetime, end: datetime, min_days: int) -> bool

# Results management
class ResultsManager:
    def save_results(self, results: dict, experiment_name: str) -> None
    def load_results(self, experiment_name: str) -> dict
    def compare_experiments(self, names: List[str]) -> pd.DataFrame
```

---

## 3. Integration Examples

### 3.1 Simple Backtest
```python
# Load config
config = load_config("configs/simple_backtest.yaml")

# Fetch data
data = fetch(tickers=["AAPL", "GOOGL", "MSFT"],
             start_date=datetime(2020, 1, 1),
             end_date=datetime(2023, 12, 31),
             features=config['features'])

# Create model
model = create_model("MACDModel", config['model'])

# Run backtest
backtester = Backtester(config['backtest'])
result = backtester.run(model, data, 
                       datetime(2022, 1, 1), 
                       datetime(2023, 12, 31))

# View results
print(result.get_metrics(['sharpe_ratio', 'max_drawdown', 'total_return']))
result.plot_equity_curve("results/equity_curve.html")
```

### 3.2 Hyperparameter Tuning
```python
# Load configs
tuning_config = load_config("configs/tune_macd.yaml")
data_config = load_config("configs/data.yaml")

# Get data chunks
train_chunks, test_chunks = fetch_chunks(
    tickers=data_config['tickers'],
    stocks_per_chunk=10,
    start_date=datetime(2020, 1, 1),
    end_date=datetime(2023, 12, 31),
    train_test_ratio=0.8,
    features=data_config['features'],
    seed=42
)

# Tune
tuner = HyperparameterTuner(tuning_config)
result = tuner.tune(
    model_class=MACDModel,
    data_chunks=(train_chunks, test_chunks),
    base_config=tuning_config['model'],
    n_trials=100,
    metric='sharpe_ratio'
)

# Save best config
save_config(result.get_best_config(), "configs/best_macd.yaml")
result.to_html_report("results/tuning_report.html")
```

### 3.3 Model Engine with Meta-Learning
```python
# Load engine config
engine_config = load_config("configs/meta_engine.yaml")

# Create engine
engine = ModelEngine(engine_config)

# Fetch data
data = fetch(tickers=engine_config['tickers'],
             start_date=datetime(2020, 1, 1),
             end_date=datetime(2023, 12, 31),
             features=engine_config['features'])

# Train all models
engine.train(data, datetime(2020, 1, 1), datetime(2022, 12, 31))

# Backtest
backtester = Backtester(engine_config['backtest'])
result = backtester.run_engine(engine, data,
                               datetime(2023, 1, 1),
                               datetime(2023, 12, 31))

# Compare individual models vs meta-model
for model_name in engine.get_model_names():
    model = engine.get_model(model_name)
    individual_result = backtester.run(model, data, ...)
    print(f"{model_name}: {individual_result.get_metrics(['sharpe_ratio'])}")
```

---

## 4. Testing Strategy

### 4.1 Unit Tests
- Each module has comprehensive unit tests
- Mock external dependencies (APIs, file I/O)
- Test edge cases and error handling
- Achieve >80% code coverage

### 4.2 Integration Tests
- Test module interactions
- End-to-end workflow tests
- Configuration validation tests
- Data pipeline tests

### 4.3 Performance Tests
- Vectorization efficiency benchmarks
- Memory usage profiling
- Scalability tests (100+ stocks)
- Parallel processing efficiency

### 4.4 Validation Tests
- Backtest accuracy (compare with known results)
- Metric calculation validation
- Model determinism (same seed = same results)
- Financial logic correctness

---

## 5. Future Enhancements

### 5.1 Trading Interface Module (Phase 2)
- Alpaca API integration
- Paper trading mode
- Live trading with risk controls
- Order execution and monitoring
- Real-time data streaming

### 5.2 Portfolio Manager Module
- Multi-model portfolio allocation
- Risk budgeting
- Dynamic position sizing
- Correlation-based diversification

### 5.3 Risk Manager Module
- Real-time risk monitoring
- Stop-loss / take-profit logic
- Exposure limits
- Drawdown controls
- Circuit breakers

### 5.4 Advanced Features
- Regime-aware model switching
- Adaptive retraining schedules
- Online learning capabilities
- Alternative data integration
- Sentiment analysis
- Options and derivatives support