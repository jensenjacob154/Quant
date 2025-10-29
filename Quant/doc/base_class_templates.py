"""
Quantitative Trading Framework - Base Class Templates
"""

from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from typing import List, Dict, Tuple, Optional, Union, Callable, Any
from dataclasses import dataclass, field
import pandas as pd
import numpy as np
import logging
from pathlib import Path
import pickle
import json

# ============================================================================
# CONFIG MODULE
# ============================================================================

class ConfigManager:
    """Centralized configuration management"""
    
    def __init__(self, config_dir: str = "configs"):
        self.config_dir = Path(config_dir)
        self.loaded_configs = {}
        self.logger = logging.getLogger(__name__)
    
    def load_config(self, config_path: str) -> Dict:
        """Load and validate YAML configuration"""
        import yaml
        
        full_path = self.config_dir / config_path
        
        if config_path in self.loaded_configs:
            return self.loaded_configs[config_path]
        
        try:
            with open(full_path, 'r') as f:
                config = yaml.safe_load(f)
            
            # Validate against schema
            schema_type = config.get('schema_type', 'unknown')
            if not self.validate_config(config, schema_type):
                raise ValueError(f"Configuration validation failed for {config_path}")
            
            self.loaded_configs[config_path] = config
            return config
            
        except Exception as e:
            self.logger.error(f"Failed to load config {config_path}: {e}")
            raise
    
    def validate_config(self, config: Dict, schema_type: str) -> bool:
        """Validate configuration against schema"""
        # TODO: Implement jsonschema validation
        required_fields = {
            'model': ['name', 'type', 'parameters'],
            'engine': ['models', 'dependencies'],
            'backtest': ['initial_capital', 'trading_costs'],
            'tuning': ['hyperparameters', 'n_trials', 'metric'],
            'data': ['tickers', 'start_date', 'end_date', 'features']
        }
        
        if schema_type not in required_fields:
            return True
        
        for field in required_fields[schema_type]:
            if field not in config:
                self.logger.error(f"Missing required field: {field}")
                return False
        
        return True
    
    def save_config(self, config: Dict, output_path: str) -> None:
        """Save configuration to YAML file"""
        import yaml
        
        full_path = self.config_dir / output_path
        full_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(full_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    
    def get_model_config(self, model_name: str) -> Dict:
        """Retrieve specific model configuration"""
        config_path = f"models/{model_name}.yaml"
        return self.load_config(config_path)
    
    def get_hyperparameter_config(self, model_name: str) -> Dict:
        """Retrieve hyperparameter tuning configuration"""
        config_path = f"tuning/{model_name}_tuning.yaml"
        return self.load_config(config_path)


# ============================================================================
# DATA MODULE
# ============================================================================

class DataFetcher:
    """Fetch financial data from external sources"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.source = config.get('source', 'yfinance')
        self.logger = logging.getLogger(__name__)
    
    def fetch_ohlcv(self, tickers: List[str], start_date: datetime, 
                    end_date: datetime) -> pd.DataFrame:
        """
        Fetch OHLCV data for given tickers and date range
        
        Returns:
            DataFrame with MultiIndex (date, ticker) and columns 
            ['open', 'high', 'low', 'close', 'volume', 'adj_close']
        """
        import yfinance as yf
        
        data_frames = []
        
        for ticker in tickers:
            try:
                df = yf.download(ticker, start=start_date, end=end_date, 
                               progress=False)
                df['ticker'] = ticker
                df = df.reset_index()
                data_frames.append(df)
            except Exception as e:
                self.logger.warning(f"Failed to fetch {ticker}: {e}")
        
        if not data_frames:
            raise ValueError("No data fetched for any ticker")
        
        # Combine and create MultiIndex
        combined = pd.concat(data_frames, ignore_index=True)
        combined.columns = [c.lower().replace(' ', '_') for c in combined.columns]
        combined = combined.set_index(['date', 'ticker'])
        
        return combined
    
    def validate_data(self, data: pd.DataFrame) -> Tuple[bool, List[str]]:
        """Validate data quality"""
        errors = []
        
        # Check for missing values
        if data.isnull().any().any():
            errors.append("Data contains null values")
        
        # Check for negative prices
        price_cols = ['open', 'high', 'low', 'close']
        for col in price_cols:
            if col in data.columns and (data[col] <= 0).any():
                errors.append(f"Negative or zero values in {col}")
        
        # Check date ordering
        dates = data.index.get_level_values(0).unique()
        if not dates.is_monotonic_increasing:
            errors.append("Dates are not in chronological order")
        
        return len(errors) == 0, errors


class DataCache:
    """Cache for fetched data"""
    
    def __init__(self, cache_dir: str = "data/cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger(__name__)
    
    def get(self, tickers: List[str], start_date: datetime, 
            end_date: datetime) -> Optional[pd.DataFrame]:
        """Retrieve data from cache if available"""
        cache_key = self._generate_key(tickers, start_date, end_date)
        cache_file = self.cache_dir / f"{cache_key}.parquet"
        
        if cache_file.exists():
            try:
                return pd.read_parquet(cache_file)
            except Exception as e:
                self.logger.warning(f"Cache read failed: {e}")
        
        return None
    
    def set(self, data: pd.DataFrame, tickers: List[str], 
            start_date: datetime, end_date: datetime) -> None:
        """Store data in cache"""
        cache_key = self._generate_key(tickers, start_date, end_date)
        cache_file = self.cache_dir / f"{cache_key}.parquet"
        
        data.to_parquet(cache_file, compression='gzip')
    
    def _generate_key(self, tickers: List[str], start_date: datetime, 
                     end_date: datetime) -> str:
        """Generate unique cache key"""
        import hashlib
        key_str = f"{'_'.join(sorted(tickers))}_{start_date}_{end_date}"
        return hashlib.md5(key_str.encode()).hexdigest()
    
    def clear_cache(self, tickers: Optional[List[str]] = None) -> None:
        """Clear cache entries"""
        if tickers is None:
            # Clear all
            for file in self.cache_dir.glob("*.parquet"):
                file.unlink()
        else:
            # Clear specific tickers (would need more sophisticated key matching)
            pass


class ChunkGenerator:
    """Generate training/testing data chunks"""
    
    def __init__(self, seed: Optional[int] = None):
        self.rng = np.random.RandomState(seed)
    
    def generate_chunks(self, tickers: List[str], stocks_per_chunk: int,
                       train_test_ratio: float) -> Tuple[List[List[str]], List[List[str]]]:
        """
        Generate balanced chunks for cross-validation
        
        Returns:
            (training_chunks, testing_chunks)
            Each chunk is a list of tickers (may contain None for padding)
        """
        # Shuffle tickers
        shuffled = self.rng.permutation(tickers)
        
        # Calculate split
        n_train = int(len(tickers) * train_test_ratio)
        train_tickers = shuffled[:n_train]
        test_tickers = shuffled[n_train:]
        
        # Create chunks
        train_chunks = self._create_balanced_chunks(train_tickers, stocks_per_chunk)
        test_chunks = self._create_balanced_chunks(test_tickers, stocks_per_chunk)
        
        return train_chunks, test_chunks
    
    def _create_balanced_chunks(self, tickers: List[str], 
                               chunk_size: int) -> List[List[str]]:
        """Create balanced chunks with padding"""
        n_chunks = (len(tickers) + chunk_size - 1) // chunk_size
        chunks = []
        
        for i in range(n_chunks):
            start_idx = i * chunk_size
            end_idx = min(start_idx + chunk_size, len(tickers))
            chunk = list(tickers[start_idx:end_idx])
            
            # Pad with None if needed
            while len(chunk) < chunk_size:
                chunk.append(None)
            
            chunks.append(chunk)
        
        return chunks


class DataModule:
    """Main data module interface"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.fetcher = DataFetcher(config)
        self.cache = DataCache(config.get('cache_dir', 'data/cache'))
        self.feature_engine = None  # Set externally
        self.logger = logging.getLogger(__name__)
    
    def fetch(self, tickers: List[str], start_date: datetime, 
              end_date: datetime, features: List[str]) -> pd.DataFrame:
        """
        Fetch data with features
        
        Returns:
            DataFrame with MultiIndex (date, ticker) containing OHLCV + features
        """
        # Check cache
        data = self.cache.get(tickers, start_date, end_date)
        
        if data is None:
            # Fetch raw data
            data = self.fetcher.fetch_ohlcv(tickers, start_date, end_date)
            self.cache.set(data, tickers, start_date, end_date)
        
        # Compute features
        if features and self.feature_engine:
            data = self.feature_engine.compute_features(data, features)
        
        return data
    
    def fetch_chunks(self, tickers: List[str], stocks_per_chunk: int,
                    start_date: datetime, end_date: datetime,
                    train_test_ratio: float, features: List[str],
                    seed: Optional[int] = None) -> Tuple[List[pd.DataFrame], List[pd.DataFrame]]:
        """Generate training and testing data chunks"""
        
        # Generate chunk structure
        generator = ChunkGenerator(seed)
        train_chunks, test_chunks = generator.generate_chunks(
            tickers, stocks_per_chunk, train_test_ratio
        )
        
        # Fetch data for each chunk
        train_data = []
        for chunk_tickers in train_chunks:
            # Remove None padding
            valid_tickers = [t for t in chunk_tickers if t is not None]
            data = self.fetch(valid_tickers, start_date, end_date, features)
            train_data.append(data)
        
        test_data = []
        for chunk_tickers in test_chunks:
            valid_tickers = [t for t in chunk_tickers if t is not None]
            data = self.fetch(valid_tickers, start_date, end_date, features)
            test_data.append(data)
        
        return train_data, test_data


# ============================================================================
# FEATURE ENGINE MODULE
# ============================================================================

class FeatureEngine:
    """Calculate and manage technical features"""
    
    def __init__(self):
        self.feature_registry = {}
        self.feature_cache = {}
        self.logger = logging.getLogger(__name__)
        self._register_default_features()
    
    def compute_features(self, data: pd.DataFrame, 
                        feature_list: List[str]) -> pd.DataFrame:
        """Compute requested features and add to dataframe"""
        result = data.copy()
        
        for feature_name in feature_list:
            if feature_name in result.columns:
                continue
            
            # Parse feature (e.g., "SMA_20" -> ("SMA", {"period": 20}))
            base_name, params = self.parse_feature_name(feature_name)
            
            if base_name not in self.feature_registry:
                raise ValueError(f"Unknown feature: {base_name}")
            
            # Compute feature
            compute_fn = self.feature_registry[base_name]
            feature_data = compute_fn(result, **params)
            result[feature_name] = feature_data
        
        return result
    
    def parse_feature_name(self, feature_str: str) -> Tuple[str, Dict]:
        """Parse feature string into base name and parameters"""
        # Handle patterns like SMA_20, RSI_14, Volatility_30D
        import re
        
        # Match patterns like: SMA_20, EMA_50, etc.
        match = re.match(r'([A-Za-z_]+)_(\d+)([A-Z]*)', feature_str)
        
        if match:
            base_name = match.group(1)
            period = int(match.group(2))
            suffix = match.group(3)
            
            params = {'period': period}
            if suffix:
                params['suffix'] = suffix
            
            return base_name, params
        else:
            # No parameters
            return feature_str, {}
    
    def register_feature(self, name: str, compute_fn: Callable,
                        dependencies: List[str], lookback: int) -> None:
        """Register a new feature"""
        self.feature_registry[name] = {
            'compute_fn': compute_fn,
            'dependencies': dependencies,
            'lookback': lookback
        }
    
    def get_required_lookback(self, feature_list: List[str]) -> int:
        """Calculate maximum lookback required for features"""
        max_lookback = 0
        
        for feature_name in feature_list:
            base_name, params = self.parse_feature_name(feature_name)
            
            if base_name in self.feature_registry:
                feature_info = self.feature_registry[base_name]
                lookback = feature_info.get('lookback', 0)
                
                # Adjust for parameters (e.g., SMA_50 needs 50 days)
                if 'period' in params:
                    lookback = max(lookback, params['period'])
                
                max_lookback = max(max_lookback, lookback)
        
        return max_lookback
    
    def _register_default_features(self):
        """Register default technical indicators"""
        
        # Simple Moving Average
        def sma(data: pd.DataFrame, period: int, **kwargs) -> pd.Series:
            return data.groupby(level='ticker')['close'].transform(
                lambda x: x.rolling(window=period).mean()
            )
        
        self.register_feature('SMA', sma, ['close'], 0)
        
        # Exponential Moving Average
        def ema(data: pd.DataFrame, period: int, **kwargs) -> pd.Series:
            return data.groupby(level='ticker')['close'].transform(
                lambda x: x.ewm(span=period, adjust=False).mean()
            )
        
        self.register_feature('EMA', ema, ['close'], 0)
        
        # RSI
        def rsi(data: pd.DataFrame, period: int = 14, **kwargs) -> pd.Series:
            def calc_rsi(prices):
                delta = prices.diff()
                gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
                loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
                rs = gain / loss
                return 100 - (100 / (1 + rs))
            
            return data.groupby(level='ticker')['close'].transform(calc_rsi)
        
        self.register_feature('RSI', rsi, ['close'], 0)
        
        # Volatility
        def volatility(data: pd.DataFrame, period: int = 20, **kwargs) -> pd.Series:
            return data.groupby(level='ticker')['close'].transform(
                lambda x: x.pct_change().rolling(window=period).std() * np.sqrt(252)
            )
        
        self.register_feature('Volatility', volatility, ['close'], 0)
        
        # Add more features as needed...


# ============================================================================
# MODEL MODULE - BASE CLASSES
# ============================================================================

@dataclass
class ModelConfig:
    """Configuration for a model"""
    name: str
    model_type: str  # 'base', 'auxiliary', 'meta'
    lookback_history: int
    training_history: int
    retrain_frequency: int  # days
    warm_start: bool = False
    save_path: Optional[str] = None
    parameters: Dict = field(default_factory=dict)


class ModelBase(ABC):
    """Abstract base class for all models"""
    
    def __init__(self, config: ModelConfig):
        self.config = config
        self.name = config.name
        self.is_trained = False
        self.training_window_start = None
        self.training_window_end = None
        self.logger = logging.getLogger(f"{__name__}.{self.name}")
    
    @abstractmethod
    def train(self, data: pd.DataFrame, start_date: datetime, 
              end_date: datetime, **kwargs) -> None:
        """
        Train the model on given data
        
        Args:
            data: MultiIndex DataFrame (date, ticker) with features
            start_date: Training start date
            end_date: Training end date
        """
        pass
    
    @abstractmethod
    def predict(self, data: pd.DataFrame, date: datetime,
                allow_retrain: bool = True) -> pd.DataFrame:
        """
        Make predictions for given date
        
        Args:
            data: MultiIndex DataFrame with sufficient history
            date: Prediction date
            allow_retrain: Whether to allow automatic retraining
            
        Returns:
            DataFrame with columns ['signal', 'confidence'] indexed by ticker
            signal: -1 (sell), 0 (hold), 1 (buy)
            confidence: 0.0 to 1.0
        """
        pass
    
    @abstractmethod
    def _train_implementation(self, data: pd.DataFrame, 
                            start_date: datetime, end_date: datetime) -> None:
        """Actual training logic (implemented by subclasses)"""
        pass
    
    @abstractmethod
    def _predict_implementation(self, data: pd.DataFrame, 
                               date: datetime) -> pd.DataFrame:
        """Actual prediction logic (implemented by subclasses)"""
        pass
    
    def get_config(self) -> Dict:
        """Get model configuration"""
        return {
            'name': self.config.name,
            'type': self.config.model_type,
            'lookback_history': self.config.lookback_history,
            'training_history': self.config.training_history,
            'retrain_frequency': self.config.retrain_frequency,
            'parameters': self.config.parameters
        }
    
    @abstractmethod
    def get_hyperparameter_space(self) -> Dict:
        """Get hyperparameter search space definition"""
        pass
    
    def save_state(self, path: Optional[str] = None) -> None:
        """Save model state"""
        save_path = path or self.config.save_path
        
        if save_path is None:
            raise ValueError("No save path specified")
        
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        state = {
            'config': self.config,
            'is_trained': self.is_trained,
            'training_window_start': self.training_window_start,
            'training_window_end': self.training_window_end,
            'model_state': self._get_model_state()
        }
        
        with open(save_path, 'wb') as f:
            pickle.dump(state, f)
    
    def load_state(self, path: Optional[str] = None) -> None:
        """Load model state"""
        load_path = path or self.config.save_path
        
        if load_path is None:
            raise ValueError("No load path specified")
        
        with open(load_path, 'rb') as f:
            state = pickle.load(f)
        
        self.config = state['config']
        self.is_trained = state['is_trained']
        self.training_window_start = state['training_window_start']
        self.training_window_end = state['training_window_end']
        self._set_model_state(state['model_state'])
    
    @abstractmethod
    def _get_model_state(self) -> Dict:
        """Get model-specific state for serialization"""
        pass
    
    @abstractmethod
    def _set_model_state(self, state: Dict) -> None:
        """Set model-specific state from serialization"""
        pass
    
    @property
    def lookback_history(self) -> int:
        """Days of historical data needed for prediction"""
        return self.config.lookback_history
    
    @property
    def training_history(self) -> int:
        """Days of data needed for training"""
        return self.config.training_history
    
    @property
    def retrain_frequency(self) -> int:
        """Days between retraining"""
        return self.config.retrain_frequency
    
    @property
    def valid_training_window(self) -> Tuple[Optional[datetime], Optional[datetime]]:
        """Current valid training window"""
        return self.training_window_start, self.training_window_end
    
    def _check_retrain_needed(self, date: datetime) -> bool:
        """Check if retraining is needed for given date"""
        if not self.is_trained:
            return True
        
        if self.training_window_end is None:
            return True
        
        # Check if date is beyond valid window
        days_since_training = (date - self.training_window_end).days
        return days_since_training > self.retrain_frequency
    
    def _validate_data(self, data: pd.DataFrame, min_days: int) -> None:
        """Validate data has sufficient history"""
        dates = data.index.get_level_values(0).unique()
        
        if len(dates) < min_days:
            raise ValueError(
                f"Insufficient data: {len(dates)} days provided, "
                f"{min_days} days required"
            )


class BaseModel(ModelBase):
    """Abstract class for base models (trend/mean-reversion)"""
    
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.model_category = None  # 'trend' or 'mean_reversion'
    
    def train(self, data: pd.DataFrame, start_date: datetime,
              end_date: datetime, **kwargs) -> None:
        """Train base model"""
        # Validate data
        required_days = self.lookback_history + self.training_history
        self._validate_data(data, required_days)
        
        # Call implementation
        self._train_implementation(data, start_date, end_date)
        
        # Update state
        self.is_trained = True
        self.training_window_start = start_date
        self.training_window_end = end_date
        
        # Save if configured
        if self.config.warm_start and self.config.save_path:
            self.save_state()
    
    def predict(self, data: pd.DataFrame, date: datetime,
                allow_retrain: bool = True) -> pd.DataFrame:
        """Make predictions"""
        # Check if retraining needed
        if allow_retrain and self._check_retrain_needed(date):
            self.logger.info(f"Retraining {self.name} for date {date}")
            
            # Calculate training window
            train_end = date - timedelta(days=1)
            train_start = train_end - timedelta(days=self.training_history)
            
            self.train(data, train_start, train_end)
        
        if not self.is_trained:
            raise ValueError(f"Model {self.name} not trained and retraining disabled")
        
        # Validate sufficient data
        self._validate_data(data, self.lookback_history)
        
        # Call implementation
        return self._predict_implementation(data, date)


class AuxiliaryModel(ModelBase):
    """Abstract class for auxiliary models (volatility, regime, etc.)"""
    
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.prediction_type = None  # 'continuous', 'categorical'
    
    def train(self, data: pd.DataFrame, start_date: datetime,
              end_date: datetime, **kwargs) -> None:
        """Train auxiliary model"""
        required_days = self.lookback_history + self.training_history
        self._validate_data(data, required_days)
        
        self._train_implementation(data, start_date, end_date)
        
        self.is_trained = True
        self.training_window_start = start_date
        self.training_window_end = end_date
        
        if self.config.warm_start and self.config.save_path:
            self.save_state()
    
    def predict(self, data: pd.DataFrame, date: datetime,
                allow_retrain: bool = True) -> pd.DataFrame:
        """
        Make auxiliary predictions
        
        Returns:
            DataFrame indexed by ticker with prediction columns
            (e.g., 'volatility', 'regime', etc.)
        """
        if allow_retrain and self._check_retrain_needed(date):
            self.logger.info(f"Retraining {self.name} for date {date}")
            
            train_end = date - timedelta(days=1)
            train_start = train_end - timedelta(days=self.training_history)
            
            self.train(data, train_start, train_end)
        
        if not self.is_trained:
            raise ValueError(f"Model {self.name} not trained")
        
        self._validate_data(data, self.lookback_history)
        
        return self._predict_implementation(data, date)


class MetaModel(ModelBase):
    """Abstract class for meta models"""
    
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.required_predictions = []  # List of model names needed
    
    def train(self, data: pd.DataFrame, start_date: datetime,
              end_date: datetime, predictions: Dict[str, pd.DataFrame],
              **kwargs) -> None:
        """
        Train meta model on historical predictions
        
        Args:
            data: Market data
            start_date: Training start
            end_date: Training end
            predictions: Dict mapping model names to their historical predictions
        """
        required_days = self.lookback_history + self.training_history
        self._validate_data(data, required_days)
        
        # Validate predictions available
        for model_name in self.required_predictions:
            if model_name not in predictions:
                raise ValueError(f"Missing predictions from {model_name}")
        
        self._train_implementation(data, start_date, end_date, predictions)
        
        self.is_trained = True
        self.training_window_start = start_date
        self.training_window_end = end_date
        
        if self.config.warm_start and self.config.save_path:
            self.save_state()
    
    def predict(self, data: pd.DataFrame, date: datetime,
                current_predictions: Dict[str, pd.DataFrame],
                allow_retrain: bool = True) -> pd.DataFrame:
        """
        Make meta predictions based on current model predictions
        
        Args:
            data: Market data
            date: Prediction date
            current_predictions: Current predictions from dependency models
            allow_retrain: Whether to allow retraining
        """
        if allow_retrain and self._check_retrain_needed(date):
            # Note: Retraining meta models requires historical predictions
            self.logger.warning(
                f"Retraining {self.name} requires historical predictions"
            )
        
        if not self.is_trained:
            raise ValueError(f"Model {self.name} not trained")
        
        # Validate predictions available
        for model_name in self.required_predictions:
            if model_name not in current_predictions:
                raise ValueError(f"Missing predictions from {model_name}")
        
        return self._predict_implementation(data, date, current_predictions)
    
    @abstractmethod
    def _predict_implementation(self, data: pd.DataFrame, date: datetime,
                               current_predictions: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Meta model prediction implementation"""
        pass


# ============================================================================
# MODEL ENGINE
# ============================================================================

class ModelEngine:
    """Orchestrate multiple models with dependency management"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.models: Dict[str, ModelBase] = {}
        self.dependencies: Dict[str, List[str]] = {}
        self.execution_order: List[str] = []
        self.prediction_cache: Dict[str, Dict[datetime, pd.DataFrame]] = {}
        self.logger = logging.getLogger(__name__)
    
    def add_model(self, name: str, model: ModelBase, 
                  dependencies: Optional[List[str]] = None) -> None:
        """Add a model to the engine"""
        self.models[name] = model
        self.dependencies[name] = dependencies or []
        
        # Recompute execution order
        self._compute_execution_order()
    
    def remove_model(self, name: str) -> None:
        """Remove a model from the engine"""
        if name in self.models:
            del self.models[name]
            del self.dependencies[name]
            self._compute_execution_order()
    
    def get_model(self, name: str) -> ModelBase:
        """Retrieve a model by name"""
        return self.models.get(name)
    
    def get_model_names(self) -> List[str]:
        """Get all model names"""
        return list(self.models.keys())
    
    def _compute_execution_order(self) -> None:
        """Compute topological order for model execution"""
        # Topological sort
        visited = set()
        order = []
        
        def visit(node):
            if node in visited:
                return
            visited.add(node)
            
            for dep in self.dependencies.get(node, []):
                if dep not in self.models:
                    raise ValueError(f"Dependency {dep} not found for {node}")
                visit(dep)
            
            order.append(node)
        
        for model_name in self.models:
            visit(model_name)
        
        self.execution_order = order
    
    def get_execution_order(self) -> List[str]:
        """Get model execution order"""
        return self.execution_order.copy()
    
    def train(self, data: pd.DataFrame, start_date: datetime,
              end_date: datetime) -> None:
        """Train all models in dependency order"""
        for model_name in self.execution_order:
            model = self.models[model_name]
            
            self.logger.info(f"Training {model_name}")
            
            if isinstance(model, MetaModel):
                # Collect predictions for meta model
                predictions = self._collect_predictions_for_training(
                    model_name, data, start_date, end_date
                )
                model.train(data, start_date, end_date, predictions)
            else:
                model.train(data, start_date, end_date)
    
    def predict(self, data: pd.DataFrame, date: datetime,
                allow_retrain: bool = True) -> Dict[str, pd.DataFrame]:
        """
        Make predictions from all models
        
        Returns:
            Dict mapping model names to their predictions
        """
        all_predictions = {}
        
        for model_name in self.execution_order:
            model = self.models[model_name]
            
            if isinstance(model, MetaModel):
                # Meta model needs current predictions
                current_preds = {
                    dep: all_predictions[dep]
                    for dep in model.required_predictions
                }
                predictions = model.predict(data, date, current_preds, allow_retrain)
            else:
                predictions = model.predict(data, date, allow_retrain)
            
            all_predictions[model_name] = predictions
            
            # Cache predictions
            if model_name not in self.prediction_cache:
                self.prediction_cache[model_name] = {}
            self.prediction_cache[model_name][date] = predictions
        
        return all_predictions
    
    def predict_sequence(self, data: pd.DataFrame, dates: List[datetime],
                        cache_predictions: bool = True) -> Dict[str, pd.DataFrame]:
        """
        Make predictions for sequence of dates
        
        Returns:
            Dict mapping model names to DataFrames with predictions over time
        """
        sequence_predictions = {name: [] for name in self.models}
        
        for date in dates:
            daily_predictions = self.predict(data, date, allow_retrain=True)
            
            for model_name, preds in daily_predictions.items():
                preds = preds.copy()
                preds['date'] = date
                sequence_predictions[model_name].append(preds)
        
        # Combine into time series
        result = {}
        for model_name, pred_list in sequence_predictions.items():
            combined = pd.concat(pred_list)
            result[model_name] = combined
        
        return result
    
    def _collect_predictions_for_training(self, meta_model_name: str,
                                         data: pd.DataFrame,
                                         start_date: datetime,
                                         end_date: datetime) -> Dict[str, pd.DataFrame]:
        """Collect historical predictions for meta model training"""
        meta_model = self.models[meta_model_name]
        
        if not isinstance(meta_model, MetaModel):
            return {}
        
        # Generate predictions from dependency models
        dates = pd.date_range(start_date, end_date, freq='D')
        predictions = {dep: [] for dep in meta_model.required_predictions}
        
        for date in dates:
            for dep_name in meta_model.required_predictions:
                dep_model = self.models[dep_name]
                pred = dep_model.predict(data, date, allow_retrain=True)
                pred['date'] = date
                predictions[dep_name].append(pred)
        
        # Combine
        result = {}
        for dep_name, pred_list in predictions.items():
            result[dep_name] = pd.concat(pred_list)
        
        return result
    
    def save_engine_state(self, path: str) -> None:
        """Save all model states"""
        save_dir = Path(path)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Save each model
        for name, model in self.models.items():
            model_path = save_dir / f"{name}.pkl"
            model.save_state(str(model_path))
        
        # Save engine config
        engine_config = {
            'models': list(self.models.keys()),
            'dependencies': self.dependencies,
            'execution_order': self.execution_order
        }
        
        with open(save_dir / 'engine_config.json', 'w') as f:
            json.dump(engine_config, f, indent=2)
    
    def load_engine_state(self, path: str) -> None:
        """Load all model states"""
        load_dir = Path(path)
        
        # Load engine config
        with open(load_dir / 'engine_config.json', 'r') as f:
            engine_config = json.load(f)
        
        # Load each model (would need model factory)
        self.dependencies = engine_config['dependencies']
        self.execution_order = engine_config['execution_order']