# === MODULE: config/__init__.py ===
# --- START ---

from Quant.config.types import (
    ModelInstanceConfig,
    TuningConfig,
    EngineConfig,
    BacktestConfig,
    DataConfig
)
from Quant.config.manager import ConfigManager
# --- END ---

# === MODULE: config/types.py ===
# --- START ---
"""
Config Module - Complete Implementation
========================================

Centralized configuration management with YAML loading, validation,
schema management, and environment variable support.
"""

import yaml
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass, field, asdict
from datetime import datetime
import os
import re
from copy import deepcopy


# ============================================================================
# CONFIGURATION DATA CLASSES
# ============================================================================

@dataclass
class ModelInstanceConfig:
    """Configuration for a single model instance"""
    schema_type: str = "model"
    name: str = ""
    version: str = "1.0.0"
    description: str = ""
    type: str = "base"  # base, auxiliary, meta
    category: Optional[str] = None  # trend_following, mean_reversion, etc.
    class_name: str = ""
    module: str = ""
    lookback_history: int = 50
    training_history: int = 252
    retrain_frequency: int = 21
    warm_start: bool = False
    save_path: Optional[str] = None
    parameters: Dict = field(default_factory=dict)
    required_features: List[str] = field(default_factory=list)
    auxiliary_dependencies: List[str] = field(default_factory=list)
    settings: Dict = field(default_factory=dict)


@dataclass
class TuningConfig:
    """Configuration for hyperparameter tuning"""
    schema_type: str = "tuning"
    name: str = ""
    version: str = "1.0.0"
    description: str = ""
    
    # Base model configuration
    base_model: Dict = field(default_factory=dict)
    
    # Hyperparameter space definitions
    hyperparameters: Dict = field(default_factory=dict)
    
    # Tuning algorithm settings
    tuning: Dict = field(default_factory=lambda: {
        'n_trials': 100,
        'timeout_hours': None,
        'n_jobs': 1,
        'sampler': 'TPESampler',
        'sampler_params': {'seed': 42},
        'pruner': None,
        'pruner_params': {}
    })
    
    # Optimization objectives
    optimization: Dict = field(default_factory=lambda: {
        'metric': 'sharpe_ratio',
        'direction': 'maximize',
        'multi_objective': None  # Optional: {'metrics': [...], 'directions': [...]}
    })
    
    # Early stopping configuration
    early_stopping: Dict = field(default_factory=lambda: {
        'enabled': False,
        'conditions': []
    })
    
    # Cross-validation settings
    cross_validation: Dict = field(default_factory=lambda: {
        'stocks_per_chunk': 10,
        'train_test_ratio': 0.8,
        'n_splits': 5
    })
    
    # Backtest configuration for evaluation
    backtest: Dict = field(default_factory=dict)
    
    # Output settings
    output: Dict = field(default_factory=lambda: {
        'save_study': True,
        'save_best_config': True,
        'generate_report': True,
        'output_dir': 'results/tuning'
    })


@dataclass
class EngineConfig:
    """Enhanced configuration for model engine"""
    schema_type: str = "engine"
    name: str = ""
    version: str = "1.0.0"
    description: str = ""
    
    # Model definitions (can be list of dicts or ModelInstanceConfig objects)
    models: List[Dict] = field(default_factory=list)
    
    # Global features available to all models
    features: List[str] = field(default_factory=list)
    
    # Execution settings
    execution: Dict = field(default_factory=lambda: {
        'parallel_models': False,
        'save_intermediate': False,
        'cache': {
            'enabled': True,
            'max_size': 1000,
            'strategy': 'lru'  # or 'fifo', 'lfu'
        },
        'error_handling': {
            'continue_on_error': True,
            'fallback_to_cache': True
        }
    })
    
    # Monitoring and logging
    monitoring: Dict = field(default_factory=lambda: {
        'enabled': True,
        'log_predictions': False,
        'track_performance': True,
        'alert_on_errors': True,
        'metrics': ['prediction_time', 'cache_hit_rate']
    })
    
    # Model factory settings (if auto-loading models)
    factory: Dict = field(default_factory=lambda: {
        'auto_load': False,
        'module_path': 'Quant.models',
        'validate_on_load': True
    })
    
    # State persistence
    persistence: Dict = field(default_factory=lambda: {
        'auto_save': False,
        'save_frequency': 'daily',  # or 'weekly', 'monthly'
        'state_dir': 'models/states',
        'keep_history': 5  # number of historical states to keep
    })


# Example usage showing how configs work together
EXAMPLE_ENGINE_CONFIG = {
    'schema_type': 'engine',
    'name': 'multi_strategy_engine',
    'version': '1.0.0',
    'description': 'Engine with trend-following and mean-reversion strategies',
    
    'models': [
        {
            'name': 'volatility_predictor',
            'type': 'auxiliary',
            'class_name': 'GARCHModel',
            'module': 'models.auxiliary.volatility',
            'lookback_history': 20,
            'training_history': 252,
            'retrain_frequency': 21,
            'parameters': {
                'p': 1,
                'q': 1
            },
            'auxiliary_dependencies': []
        },
        {
            'name': 'macd_trend',
            'type': 'base',
            'category': 'trend_following',
            'class_name': 'MACDModel',
            'module': 'models.trend.macd',
            'lookback_history': 50,
            'training_history': 252,
            'retrain_frequency': 21,
            'parameters': {
                'short_period': 12,
                'long_period': 26,
                'signal_period': 9
            },
            'auxiliary_dependencies': ['volatility_predictor']
        },
        {
            'name': 'rsi_mean_reversion',
            'type': 'base',
            'category': 'mean_reversion',
            'class_name': 'RSIModel',
            'module': 'models.mean_reversion.rsi',
            'lookback_history': 30,
            'training_history': 252,
            'retrain_frequency': 21,
            'parameters': {
                'period': 14,
                'overbought': 70,
                'oversold': 30
            },
            'auxiliary_dependencies': []
        },
        {
            'name': 'meta_ensemble',
            'type': 'meta',
            'class_name': 'WeightedEnsemble',
            'module': 'models.meta.ensemble',
            'lookback_history': 50,
            'training_history': 252,
            'retrain_frequency': 21,
            'parameters': {
                'combination_method': 'weighted_average',
                'learning_rate': 0.01
            },
            'auxiliary_dependencies': ['macd_trend', 'rsi_mean_reversion']
        }
    ],
    
    'features': [
        'close', 'volume', 'high', 'low',
        'SMA_20', 'SMA_50', 'EMA_12', 'EMA_26',
        'RSI_14', 'MACD', 'ATR_14'
    ],
    
    'execution': {
        'parallel_models': False,
        'save_intermediate': True,
        'cache': {
            'enabled': True,
            'max_size': 1000,
            'strategy': 'lru'
        },
        'error_handling': {
            'continue_on_error': True,
            'fallback_to_cache': True
        }
    },
    
    'monitoring': {
        'enabled': True,
        'log_predictions': False,
        'track_performance': True,
        'alert_on_errors': True,
        'metrics': ['prediction_time', 'cache_hit_rate', 'retrain_frequency']
    },
    
    'factory': {
        'auto_load': True,
        'module_path': 'Quant.models',
        'validate_on_load': True
    },
    
    'persistence': {
        'auto_save': True,
        'save_frequency': 'weekly',
        'state_dir': 'models/states/multi_strategy',
        'keep_history': 5
    }
}


@dataclass
class BacktestConfig:
    """Configuration for backtesting"""
    schema_type: str = "backtest"
    name: str = ""
    description: str = ""
    portfolio: Dict = field(default_factory=dict)
    trading_costs: Dict = field(default_factory=dict)
    risk_management: Dict = field(default_factory=dict)
    execution: Dict = field(default_factory=dict)
    benchmark: Dict = field(default_factory=dict)
    metrics: List[str] = field(default_factory=list)
    visualization: Dict = field(default_factory=dict)
    reporting: Dict = field(default_factory=dict)
    data_export: Dict = field(default_factory=dict)


@dataclass
class DataConfig:
    """Configuration for data module"""
    schema_type: str = "data"
    sources: Dict = field(default_factory=dict)
    cache: Dict = field(default_factory=dict)
    universe: Dict = field(default_factory=dict)
    date_ranges: Dict = field(default_factory=dict)
    features: Dict = field(default_factory=dict)
    quality_checks: Dict = field(default_factory=dict)
    cross_validation: Dict = field(default_factory=dict)
    preprocessing: Dict = field(default_factory=dict)
    performance: Dict = field(default_factory=dict)
# --- END ---

# === MODULE: config/test.py ===
# --- START ---
"""
Unit tests and runnable demonstration for the Config module.
"""
import unittest
import tempfile
import os
import yaml
import shutil
from pathlib import Path
from unittest.mock import patch, MagicMock

from Quant.config.manager import ConfigManager

class ConfigTests(unittest.TestCase):
    """Test suite for the ConfigManager class."""

    # --- Dummy YAML Content for testing ---
    VALID_MODEL_YAML = """
    schema_type: model
    name: "macd_test_model"
    version: "1.0.0"
    description: "A simple trend-following model"
    type: "base"
    class_name: "MACDModel"
    module: "models.trend.macd"
    lookback_history: 50
    training_history: 252
    retrain_frequency: 21
    parameters:
      short_period: 12
      long_period: 26
    required_features:
      - "close"
    auxiliary_dependencies: []
    settings: {}
    """

    INVALID_MODEL_YAML = """
    schema_type: model
    version: "1.0.0"
    description: "Missing required fields: name, parameters"
    type: "base"
    class_name: "MACDModel"
    module: "models.trend.macd"
    required_features:
      - "close"
    """ # Missing 'name' and 'parameters' which are required by ConfigManager.validate_config

    VALID_BACKTEST_YAML = """
    schema_type: backtest
    name: "simple_backtest"
    description: "A basic backtest run"
    portfolio:
      initial_capital: 100000
    trading_costs:
      commission: 0.001
    metrics:
      - "sharpe_ratio"
    """ # Contains 'initial_capital' and 'trading_costs' which are required for 'backtest'


    def setUp(self):
        """Set up a temporary directory for config files."""
        # Create a temporary directory for unit tests
        self.temp_dir = Path(tempfile.mkdtemp())
        self.config_manager = ConfigManager(config_dir=str(self.temp_dir))
        
        (self.temp_dir / "models").mkdir(exist_ok=True)
        (self.temp_dir / "backtests").mkdir(exist_ok=True)

    def tearDown(self):
        """Clean up the temporary directory."""
        shutil.rmtree(self.temp_dir)

    # ========================================================================
    # Unit Test Cases
    # ========================================================================

    def _write_config_file(self, filename: str, content: str) -> Path:
        """Helper function to write content to a temporary config file."""
        file_path = self.temp_dir / filename
        with open(file_path, 'w') as f:
            f.write(content)
        return file_path

    def test_01_load_valid_model_config(self):
        """Test loading a valid model configuration."""
        self._write_config_file("models/valid_model.yaml", self.VALID_MODEL_YAML)
        config = self.config_manager.load_config("models/valid_model.yaml")
        self.assertIsInstance(config, dict)
        self.assertEqual(config.get('name'), 'macd_test_model')

    def test_02_load_valid_backtest_config(self):
        """Test loading a valid backtest configuration."""
        self._write_config_file("backtests/valid_backtest.yaml", self.VALID_BACKTEST_YAML)
        config = self.config_manager.load_config("backtests/valid_backtest.yaml")
        self.assertIsInstance(config, dict)
        self.assertEqual(config.get('name'), 'simple_backtest')
        
    def test_03_load_invalid_model_config_fails_validation(self):
        """Test that loading a config missing required fields fails validation."""
        self._write_config_file("models/invalid_model.yaml", self.INVALID_MODEL_YAML)
        with self.assertRaises(ValueError) as cm:
            self.config_manager.load_config("models/invalid_model.yaml")
        self.assertIn("Configuration validation failed", str(cm.exception))

    def test_04_save_config_creates_file(self):
        """Test saving a config to a YAML file."""
        config_data = yaml.safe_load(self.VALID_MODEL_YAML)
        output_path = "models/output_model.yaml"
        full_path = self.temp_dir / output_path
        self.config_manager.save_config(config_data, output_path)
        self.assertTrue(full_path.exists())


# --- END ---

# === MODULE: config/utils.py ===
# --- START ---
"""
Config Module - Complete Implementation
========================================

Centralized configuration management with YAML loading, validation,
schema management, and environment variable support.
"""

import yaml
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass, field, asdict
from datetime import datetime
import os
import re
from copy import deepcopy


from Quant.config.manager import ConfigManager

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def load_config(config_path: str, config_dir: str = "configs") -> Dict:
    """
    Convenience function to load a configuration.
    
    Args:
        config_path: Path to config file
        config_dir: Root config directory
        
    Returns:
        Configuration dictionary
    """
    manager = ConfigManager(config_dir)
    return manager.load_config(config_path)


def validate_config_file(config_path: str, config_dir: str = "configs") -> bool:
    """
    Validate a configuration file.
    
    Args:
        config_path: Path to config file
        config_dir: Root config directory
        
    Returns:
        True if valid, False otherwise
    """
    try:
        manager = ConfigManager(config_dir)
        manager.load_config(config_path, validate=True)
        return True
    except Exception as e:
        logging.error(f"Validation failed: {e}")
        return False


def create_config_template(schema_type: str, output_path: str,
                          config_dir: str = "configs") -> None:
    """
    Create a configuration template.
    
    Args:
        schema_type: Type of config
        output_path: Where to save
        config_dir: Root config directory
    """
    manager = ConfigManager(config_dir)
    manager.create_template(schema_type, output_path)
# --- END ---

# === MODULE: config/manager.py ===
# --- START ---
"""
Config Manager - Centralized Configuration Management
======================================================

Manages loading, validation, and creation of all configuration types.
"""

import yaml
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
from dataclasses import asdict
from datetime import datetime
import os
import re
from copy import deepcopy

from Quant.config.types import *

class ConfigManager:
    """
    Centralized configuration management with validation.
    
    Features:
    - YAML configuration loading
    - Schema validation
    - Environment variable substitution
    - Configuration inheritance
    - Caching for performance
    """
    
    def __init__(self, config_dir: str = "configs"):
        """
        Initialize config manager.
        
        Args:
            config_dir: Root directory for configuration files
        """
        self.config_dir = Path(config_dir)
        self.loaded_configs: Dict[str, Dict] = {}
        self.config_classes: Dict[str, type] = {
            'model': ModelInstanceConfig,
            'tuning': TuningConfig,
            'engine': EngineConfig,
            'backtest': BacktestConfig,
            'data': DataConfig
        }
        self.logger = logging.getLogger(__name__)
        
        # Ensure config directory exists
        self.config_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger.info(f"ConfigManager initialized with root: {self.config_dir}")
    
    def load_config(self, config_path: str,
                   validate: bool = True,
                   use_cache: bool = True) -> Dict:
        """
        Load and validate YAML configuration.
        
        Args:
            config_path: Relative path from config_dir
            validate: Whether to validate against schema
            use_cache: Whether to use cached config if available
            
        Returns:
            Configuration dictionary
        """
        # Check cache
        if use_cache and config_path in self.loaded_configs:
            self.logger.debug(f"Using cached config: {config_path}")
            return deepcopy(self.loaded_configs[config_path])
        
        # Construct full path
        full_path = self.config_dir / config_path
        
        if not full_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {full_path}")
        
        try:
            # Load YAML
            with open(full_path, 'r') as f:
                config = yaml.safe_load(f)
            
            if config is None:
                raise ValueError(f"Empty configuration file: {config_path}")
            
            # Substitute environment variables
            config = self._substitute_env_vars(config)
            
            # Handle includes
            if 'includes' in config:
                config = self._process_includes(config)
            
            # Validate
            if validate:
                schema_type = config.get('schema_type', 'unknown')
                if not self.validate_config(config, schema_type):
                    raise ValueError(f"Configuration validation failed for {config_path}")
            
            # Cache
            if use_cache:
                self.loaded_configs[config_path] = deepcopy(config)
            
            self.logger.info(f"Loaded config: {config_path}")
            
            return config
            
        except Exception as e:
            self.logger.error(f"Failed to load config {config_path}: {e}")
            raise
    
    def load_config_as_dataclass(self, config_path: str) -> Any:
        """
        Load configuration and convert to appropriate dataclass.
        
        Args:
            config_path: Relative path from config_dir
            
        Returns:
            Dataclass instance (ModelInstanceConfig, TuningConfig, etc.)
        """
        config = self.load_config(config_path)
        schema_type = config.get('schema_type')
        
        if schema_type not in self.config_classes:
            raise ValueError(f"Unknown schema type: {schema_type}")
        
        config_class = self.config_classes[schema_type]
        
        try:
            return config_class(**config)
        except TypeError as e:
            self.logger.error(f"Failed to convert config to dataclass: {e}")
            raise
    
    def validate_config(self, config: Dict, schema_type: str) -> bool:
        """
        Validate configuration against schema.
        
        Args:
            config: Configuration dictionary
            schema_type: Type of schema to validate against
            
        Returns:
            True if valid, False otherwise
        """
        # Define required fields for each schema type
        required_fields = {
            'model': ['name', 'type', 'class_name', 'parameters'],
            'tuning': ['base_model', 'hyperparameters'],
            'engine': ['name', 'models'],
            'backtest': ['portfolio', 'trading_costs', 'metrics'],
            'data': ['sources', 'universe', 'features']
        }
        
        if schema_type not in required_fields:
            self.logger.warning(f"No validation rules for schema type: {schema_type}")
            return True
        
        # Check required fields
        for field in required_fields[schema_type]:
            if field not in config:
                self.logger.error(f"Missing required field: {field}")
                return False
        
        # Type-specific validation
        if schema_type == 'model':
            return self._validate_model_config(config)
        elif schema_type == 'tuning':
            return self._validate_tuning_config(config)
        elif schema_type == 'engine':
            return self._validate_engine_config(config)
        elif schema_type == 'backtest':
            return self._validate_backtest_config(config)
        elif schema_type == 'data':
            return self._validate_data_config(config)
        
        return True
    
    def _validate_tuning_config(self, config: Dict) -> bool:
        """Validate tuning configuration"""
        # Check base_model
        if not config.get('base_model'):
            self.logger.error("base_model is empty")
            return False
        
        # Check hyperparameters
        if not config.get('hyperparameters'):
            self.logger.error("No hyperparameters defined")
            return False
        
        # Validate each hyperparameter
        for param_name, param_config in config['hyperparameters'].items():
            if 'type' not in param_config:
                self.logger.error(f"Hyperparameter {param_name} missing type")
                return False
            
            param_type = param_config['type']
            
            # Validate type-specific fields
            if param_type in ['int', 'float']:
                if 'range' not in param_config:
                    self.logger.error(f"Hyperparameter {param_name} missing range")
                    return False
                if len(param_config['range']) != 2:
                    self.logger.error(f"Hyperparameter {param_name} range must have 2 values")
                    return False
            elif param_type == 'categorical':
                if 'values' not in param_config:
                    self.logger.error(f"Hyperparameter {param_name} missing values")
                    return False
                if not param_config['values']:
                    self.logger.error(f"Hyperparameter {param_name} values list is empty")
                    return False
        
        # Check tuning settings
        tuning = config.get('tuning', {})
        if tuning.get('n_trials', 0) <= 0:
            self.logger.error("n_trials must be positive")
            return False
        
        # Check optimization settings
        optimization = config.get('optimization', {})
        if not optimization.get('metric'):
            self.logger.error("optimization metric not specified")
            return False
        
        direction = optimization.get('direction', '').lower()
        if direction not in ['maximize', 'minimize']:
            self.logger.error(f"Invalid optimization direction: {direction}")
            return False
        
        return True
    
    def _validate_model_config(self, config: Dict) -> bool:
        """Validate model configuration"""
        # Check model type
        valid_types = ['base', 'auxiliary', 'meta']
        if config['type'] not in valid_types:
            self.logger.error(f"Invalid model type: {config['type']}")
            return False
        
        # Check numeric values
        if config.get('lookback_history', 0) <= 0:
            self.logger.error("lookback_history must be positive")
            return False
        
        if config.get('training_history', 0) <= 0:
            self.logger.error("training_history must be positive")
            return False
        
        if config.get('retrain_frequency', 0) <= 0:
            self.logger.error("retrain_frequency must be positive")
            return False
        
        return True
    
    def _validate_engine_config(self, config: Dict) -> bool:
        """Validate engine configuration"""
        # Check models list
        if not config.get('models'):
            self.logger.error("No models defined in engine")
            return False
        
        # Validate each model
        model_names = set()
        for model_config in config['models']:
            if 'name' not in model_config:
                self.logger.error("Model missing name")
                return False
            
            # Check for duplicate names
            if model_config['name'] in model_names:
                self.logger.error(f"Duplicate model name: {model_config['name']}")
                return False
            
            model_names.add(model_config['name'])
        
        return True
    
    def _validate_backtest_config(self, config: Dict) -> bool:
        """Validate backtest configuration"""
        # Check portfolio settings
        portfolio = config.get('portfolio', {})
        if portfolio.get('initial_capital', 0) <= 0:
            self.logger.error("initial_capital must be positive")
            return False
        
        # Check metrics
        if not config.get('metrics'):
            self.logger.error("No metrics defined")
            return False
        
        return True
    
    def _validate_data_config(self, config: Dict) -> bool:
        """Validate data configuration"""
        # Check sources
        if not config.get('sources'):
            self.logger.error("No data sources defined")
            return False
        
        # Check universe
        universe = config.get('universe', {})
        has_tickers = bool(universe.get('tickers'))
        has_file = bool(universe.get('ticker_file'))
        has_predefined = bool(universe.get('predefined'))
        
        if not (has_tickers or has_file or has_predefined):
            self.logger.error("No ticker universe defined")
            return False
        
        return True
    
    def save_config(self, config: Union[Dict, Any], output_path: str,
                   add_timestamp: bool = False) -> None:
        """
        Save configuration to YAML file.
        
        Args:
            config: Configuration dictionary or dataclass instance
            output_path: Relative path from config_dir
            add_timestamp: Whether to add timestamp to filename
        """
        # Convert dataclass to dict if needed
        if not isinstance(config, dict):
            config = asdict(config)
        
        full_path = self.config_dir / output_path
        
        # Add timestamp if requested
        if add_timestamp:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            full_path = full_path.parent / f"{full_path.stem}_{timestamp}{full_path.suffix}"
        
        # Ensure directory exists
        full_path.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            with open(full_path, 'w') as f:
                yaml.dump(config, f, default_flow_style=False, sort_keys=False)
            
            self.logger.info(f"Saved config to: {full_path}")
            
        except Exception as e:
            self.logger.error(f"Failed to save config: {e}")
            raise
    
    def create_tuning_config(self, model_name: str, base_model_config: Dict,
                            hyperparameter_space: Dict, n_trials: int = 100,
                            metric: str = 'sharpe_ratio',
                            direction: str = 'maximize',
                            enable_early_stopping: bool = True) -> TuningConfig:
        """
        Create a TuningConfig with sensible defaults
        
        Args:
            model_name: Name of the model being tuned
            base_model_config: Base model configuration
            hyperparameter_space: Hyperparameter definitions
            n_trials: Number of optimization trials
            metric: Metric to optimize
            direction: 'maximize' or 'minimize'
            enable_early_stopping: Whether to enable early stopping
            
        Returns:
            TuningConfig instance
        """
        config = TuningConfig(
            name=f"{model_name}_tuning",
            description=f"Hyperparameter tuning for {model_name}",
            base_model=base_model_config,
            hyperparameters=hyperparameter_space
        )
        
        # Update tuning settings
        config.tuning['n_trials'] = n_trials
        
        # Update optimization settings
        config.optimization['metric'] = metric
        config.optimization['direction'] = direction
        
        # Configure early stopping
        if enable_early_stopping:
            config.early_stopping = create_early_stopping_config()
        
        return config
    
    def _substitute_env_vars(self, config: Any) -> Any:
        """Recursively substitute environment variables in config."""
        if isinstance(config, dict):
            return {k: self._substitute_env_vars(v) for k, v in config.items()}
        elif isinstance(config, list):
            return [self._substitute_env_vars(item) for item in config]
        elif isinstance(config, str):
            pattern = r'\$\{([^}:]+)(?::([^}]*))?\}'
            
            def replacer(match):
                var_name = match.group(1)
                default_value = match.group(2)
                value = os.environ.get(var_name, default_value)
                if value is None:
                    raise ValueError(f"Environment variable not found: {var_name}")
                return value
            
            return re.sub(pattern, replacer, config)
        else:
            return config
    
    def _process_includes(self, config: Dict) -> Dict:
        """Process config includes (merge other configs)."""
        includes = config.pop('includes', [])
        merged = deepcopy(config)
        
        for include_path in includes:
            included_config = self.load_config(include_path, validate=False)
            merged = self._deep_merge(merged, included_config)
        
        return merged
    
    def _deep_merge(self, base: Dict, override: Dict) -> Dict:
        """Deep merge two dictionaries."""
        result = deepcopy(base)
        
        for key, value in override.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = self._deep_merge(result[key], value)
            else:
                result[key] = deepcopy(value)
        
        return result
    
    def create_template(self, schema_type: str, output_path: str) -> None:
        """Create a template configuration file."""
        templates = {
            'model': self._create_model_template(),
            'tuning': self._create_tuning_template(),
            'engine': self._create_engine_template(),
            'backtest': self._create_backtest_template(),
            'data': self._create_data_template()
        }
        
        if schema_type not in templates:
            raise ValueError(f"Unknown schema type: {schema_type}")
        
        template = templates[schema_type]
        self.save_config(template, output_path)
    
    def _create_tuning_template(self) -> Dict:
        """Create tuning config template"""
        return {
            'schema_type': 'tuning',
            'name': 'model_tuning',
            'version': '1.0.0',
            'description': 'Hyperparameter tuning configuration',
            'base_model': {
                'name': 'model_name',
                'type': 'base',
                'class_name': 'ModelClass',
                'lookback_history': 50,
                'training_history': 252,
                'retrain_frequency': 21,
                'parameters': {}
            },
            'hyperparameters': {
                'param1': {
                    'type': 'int',
                    'range': [10, 100],
                    'default': 50,
                    'step': 10
                },
                'param2': {
                    'type': 'float',
                    'range': [0.001, 0.1],
                    'default': 0.01,
                    'log': True
                },
                'param3': {
                    'type': 'categorical',
                    'values': ['option1', 'option2', 'option3'],
                    'default': 'option1'
                }
            },
            'tuning': {
                'n_trials': 100,
                'timeout_hours': None,
                'n_jobs': 1,
                'sampler': 'TPESampler',
                'sampler_params': {'seed': 42},
                'pruner': 'MedianPruner',
                'pruner_params': {
                    'n_startup_trials': 5,
                    'n_warmup_steps': 10
                }
            },
            'optimization': {
                'metric': 'sharpe_ratio',
                'direction': 'maximize',
                'multi_objective': None
            },
            'early_stopping': {
                'enabled': True,
                'conditions': [
                    {'type': 'null_prediction_rate', 'threshold': 0.8},
                    {'type': 'baseline_underperformance', 'threshold': -0.2},
                    {'type': 'sharpe_ratio', 'threshold': -0.5}
                ]
            },
            'cross_validation': {
                'stocks_per_chunk': 10,
                'train_test_ratio': 0.8,
                'n_splits': 5
            },
            'backtest': {
                'initial_capital': 100000,
                'commission': 0.001
            },
            'output': {
                'save_study': True,
                'save_best_config': True,
                'generate_report': True,
                'output_dir': 'results/tuning'
            }
        }
    
    def _create_model_template(self) -> Dict:
        """Create model config template"""
        return {
            'schema_type': 'model',
            'name': 'model_name',
            'version': '1.0.0',
            'description': 'Model description',
            'type': 'base',
            'category': 'trend_following',
            'class_name': 'ModelClass',
            'module': 'models.module',
            'lookback_history': 50,
            'training_history': 252,
            'retrain_frequency': 21,
            'warm_start': False,
            'save_path': 'models/saved_states/model_name.pkl',
            'parameters': {
                'param1': 'value1',
                'param2': 'value2'
            },
            'required_features': ['close', 'volume'],
            'auxiliary_dependencies': [],
            'settings': {'normalize_inputs': True}
        }
    
    def _create_engine_template(self) -> Dict:
        """Create engine config template"""
        return {
            'schema_type': 'engine',
            'name': 'engine_name',
            'version': '1.0.0',
            'description': 'Engine description',
            'models': [
                {
                    'name': 'model1',
                    'type': 'base',
                    'class_name': 'Model1Class',
                    'dependencies': [],
                    'parameters': {}
                }
            ],
            'features': ['close', 'volume'],
            'execution': {
                'parallel_models': False,
                'cache_predictions': True
            }
        }
    
    def _create_backtest_template(self) -> Dict:
        """Create backtest config template"""
        return {
            'schema_type': 'backtest',
            'name': 'backtest_name',
            'description': 'Backtest description',
            'portfolio': {
                'initial_capital': 100000,
                'position_sizing': {
                    'method': 'equal_weight',
                    'max_position_size': 0.1
                }
            },
            'trading_costs': {
                'commission': {'rate': 0.001},
                'slippage': {'rate': 0.0005}
            },
            'metrics': ['sharpe_ratio', 'max_drawdown', 'total_return']
        }
    
    def _create_data_template(self) -> Dict:
        """Create data config template"""
        return {
            'schema_type': 'data',
            'sources': {
                'primary': {'provider': 'yfinance'}
            },
            'cache': {
                'enabled': True,
                'cache_dir': 'data/cache'
            },
            'universe': {
                'tickers': ['AAPL', 'GOOGL', 'MSFT']
            },
            'date_ranges': {
                'train': {
                    'start': '2020-01-01',
                    'end': '2023-12-31'
                }
            },
            'features': {
                'base': ['close', 'volume'],
                'technical': ['SMA_20', 'RSI_14']
            }
        }
# --- END ---

# === MODULE: model_engine.py ===
# --- START ---
"""
Model Engine - Complete Implementation
======================================

Orchestrates multiple models with dependency management, caching,
and coordinated prediction workflows.
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Optional, Tuple, Set, Any
from datetime import datetime, timedelta
from pathlib import Path
from collections import defaultdict, deque
import json
import pickle
import warnings

from Quant.data.lazy_data import LazyDataFrame

warnings.filterwarnings('ignore')


# ============================================================================
# MODEL ENGINE
# ============================================================================

class ModelEngine:
    """
    Orchestrate multiple models with dependency management.
    
    Features:
    - Automatic dependency resolution
    - Prediction caching for meta-models
    - Parallel execution where possible
    - State management and persistence
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize model engine.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        
        # Model storage
        self.models: Dict[str, Any] = {}  # name -> ModelBase instance
        self.dependencies: Dict[str, List[str]] = {}  # name -> list of dependency names
        self.execution_order: List[str] = []
        
        # Prediction cache
        self.prediction_cache: Dict[str, Dict[datetime, pd.DataFrame]] = defaultdict(dict)
        self.cache_enabled = self.config.get('cache_predictions', True)
        self.max_cache_size = self.config.get('prediction_cache_size', 1000)
        
        # Performance tracking
        self.prediction_times: Dict[str, List[float]] = defaultdict(list)
        
        # Settings
        self.parallel_execution = self.config.get('parallel_models', False)
        self.save_intermediate = self.config.get('save_intermediate', False)
        
        self.logger = logging.getLogger(__name__)
        self.logger.info("Model engine initialized")
    
    def add_model(self, name: str, model: Any,
                  dependencies: Optional[List[str]] = None) -> None:
        """
        Add a model to the engine.
        
        Args:
            name: Unique model name
            model: ModelBase instance
            dependencies: List of model names this model depends on
        """
        if name in self.models:
            raise ValueError(f"Model '{name}' already exists in engine")
        
        self.models[name] = model
        self.dependencies[name] = dependencies or []
        
        # Validate dependencies exist
        for dep in self.dependencies[name]:
            if dep not in self.models and dep != name:
                self.logger.warning(
                    f"Model '{name}' depends on '{dep}' which is not yet added"
                )
        
        # Recompute execution order
        self._compute_execution_order()
        
        self.logger.info(
            f"Added model '{name}' with {len(self.dependencies[name])} dependencies"
        )
    
    def remove_model(self, name: str) -> None:
        """
        Remove a model from the engine.
        
        Args:
            name: Model name to remove
        """
        if name not in self.models:
            raise ValueError(f"Model '{name}' not found in engine")
        
        # Check if other models depend on this one
        dependents = [
            model_name for model_name, deps in self.dependencies.items()
            if name in deps and model_name != name
        ]
        
        if dependents:
            raise ValueError(
                f"Cannot remove '{name}': models {dependents} depend on it"
            )
        
        del self.models[name]
        del self.dependencies[name]
        
        # Clear from cache
        if name in self.prediction_cache:
            del self.prediction_cache[name]
        
        # Recompute execution order
        self._compute_execution_order()
        
        self.logger.info(f"Removed model '{name}'")
    
    def get_model(self, name: str) -> Any:
        """
        Retrieve a model by name.
        
        Args:
            name: Model name
            
        Returns:
            ModelBase instance
        """
        if name not in self.models:
            raise ValueError(f"Model '{name}' not found in engine")
        
        return self.models[name]
    
    def get_model_names(self) -> List[str]:
        """Get all model names."""
        return list(self.models.keys())
    
    def get_execution_order(self) -> List[str]:
        """Get model execution order (topologically sorted)."""
        return self.execution_order.copy()
    
    def _compute_execution_order(self) -> None:
        """
        Compute topological order for model execution.
        
        Uses depth-first search to resolve dependencies.
        """
        # Detect cycles
        if self._has_circular_dependency():
            raise ValueError("Circular dependency detected in model graph")
        
        # Topological sort using DFS
        visited = set()
        order = []
        
        def visit(node: str):
            if node in visited:
                return
            
            visited.add(node)
            
            # Visit dependencies first
            for dep in self.dependencies.get(node, []):
                if dep in self.models:
                    visit(dep)
            
            order.append(node)
        
        # Visit all nodes
        for model_name in self.models:
            visit(model_name)
        
        self.execution_order = order
        
        self.logger.debug(f"Execution order: {self.execution_order}")
    
    def _has_circular_dependency(self) -> bool:
        """Check for circular dependencies."""
        visited = set()
        rec_stack = set()
        
        def has_cycle(node: str) -> bool:
            visited.add(node)
            rec_stack.add(node)
            
            for dep in self.dependencies.get(node, []):
                if dep not in self.models:
                    continue
                
                if dep not in visited:
                    if has_cycle(dep):
                        return True
                elif dep in rec_stack:
                    return True
            
            rec_stack.remove(node)
            return False
        
        for model_name in self.models:
            if model_name not in visited:
                if has_cycle(model_name):
                    return True
        
        return False
    
    def train(self, data: LazyDataFrame, start_date: datetime,
              end_date: datetime) -> None:
        """
        Train all models in dependency order.
        
        Args:
            data: Training data
            start_date: Training start date
            end_date: Training end date
        """
        self.logger.info(
            f"Training {len(self.models)} models from {start_date.date()} "
            f"to {end_date.date()}"
        )
        
        for i, model_name in enumerate(self.execution_order, 1):
            model = self.models[model_name]
            
            self.logger.info(
                f"Training model {i}/{len(self.models)}: {model_name}"
            )
            
            try:
                # Check if it's a meta model
                if hasattr(model, 'required_predictions') and model.required_predictions:
                    # Meta model needs historical predictions
                    predictions = self._collect_predictions_for_training(
                        model_name, data, start_date, end_date
                    )
                    model.train(data, start_date, end_date, predictions)
                else:
                    # Regular model
                    model.train(data, start_date, end_date)
                
                self.logger.info(f"✓ {model_name} training complete")
                
            except Exception as e:
                self.logger.error(f"✗ {model_name} training failed: {e}")
                raise
        
        self.logger.info("All models trained successfully")
    
    def predict(self, data: LazyDataFrame, date: datetime,
                allow_retrain: bool = True) -> Dict[str, pd.DataFrame]:
        """
        Make predictions from all models.
        
        Args:
            data: Market data
            date: Prediction date
            allow_retrain: Whether to allow automatic retraining
            
        Returns:
            Dict mapping model names to their predictions
        """
        all_predictions = {}
        
        for model_name in self.execution_order:
            model = self.models[model_name]
            
            try:
                # Check cache first
                if self.cache_enabled and model_name in self.prediction_cache:
                    if date in self.prediction_cache[model_name]:
                        self.logger.debug(f"Using cached predictions for {model_name}")
                        all_predictions[model_name] = self.prediction_cache[model_name][date]
                        continue
                
                # Track prediction time
                import time
                start_time = time.time()
                
                # Check if it's a meta model
                if hasattr(model, 'required_predictions') and model.required_predictions:
                    # Meta model needs current predictions from dependencies
                    current_preds = {
                        dep: all_predictions[dep]
                        for dep in model.required_predictions
                        if dep in all_predictions
                    }
                    
                    # Validate all dependencies are available
                    missing = [
                        dep for dep in model.required_predictions
                        if dep not in current_preds
                    ]
                    
                    if missing:
                        raise ValueError(
                            f"Missing predictions for {model_name}: {missing}"
                        )
                    
                    predictions = model.predict(data, date, current_preds, allow_retrain)
                else:
                    # Regular model
                    predictions = model.predict(data, date, allow_retrain)
                
                elapsed = time.time() - start_time
                self.prediction_times[model_name].append(elapsed)
                
                # Store predictions
                all_predictions[model_name] = predictions
                
                # Cache predictions
                if self.cache_enabled:
                    self._cache_prediction(model_name, date, predictions)
                
                self.logger.debug(
                    f"{model_name} prediction complete ({elapsed:.3f}s)"
                )
                
            except Exception as e:
                self.logger.error(f"Error predicting with {model_name}: {e}")
                # Create empty prediction as fallback
                all_predictions[model_name] = pd.DataFrame(
                    columns=['signal', 'confidence']
                )
        
        return all_predictions
    
    def predict_sequence(self, data: LazyDataFrame, dates: List[datetime],
                        allow_retrain: bool = True,
                        show_progress: bool = True) -> Dict[str, pd.DataFrame]:
        """
        Make predictions for a sequence of dates.
        
        Args:
            data: Market data
            dates: List of prediction dates
            allow_retrain: Whether to allow retraining
            show_progress: Whether to show progress
            
        Returns:
            Dict mapping model names to DataFrames with predictions over time
        """
        self.logger.info(f"Making predictions for {len(dates)} dates")
        
        # Store predictions for each model
        sequence_predictions = {name: [] for name in self.models}
        
        # Predict for each date
        for i, date in enumerate(dates, 1):
            if show_progress and i % 10 == 0:
                self.logger.info(f"Progress: {i}/{len(dates)} dates")
            
            try:
                daily_predictions = self.predict(data, date, allow_retrain)
                
                # Add date to each prediction
                for model_name, preds in daily_predictions.items():
                    if not preds.empty:
                        preds = preds.copy()
                        preds['date'] = date
                        sequence_predictions[model_name].append(preds)
                
            except Exception as e:
                self.logger.warning(f"Error predicting for {date.date()}: {e}")
                continue
        
        # Combine predictions into time series
        result = {}
        for model_name, pred_list in sequence_predictions.items():
            if pred_list:
                combined = pd.concat(pred_list, ignore_index=True)
                # Set multi-index (date, ticker)
                if 'date' in combined.columns and len(combined) > 0:
                    combined = combined.set_index(['date', combined.index])
                    combined.index.names = ['date', 'ticker']
                result[model_name] = combined
            else:
                result[model_name] = pd.DataFrame()
        
        self.logger.info("Sequence prediction complete")
        
        return result
    
    def _cache_prediction(self, model_name: str, date: datetime,
                         predictions: pd.DataFrame) -> None:
        """Cache prediction for a model."""
        self.prediction_cache[model_name][date] = predictions.copy()
        
        # Limit cache size
        if len(self.prediction_cache[model_name]) > self.max_cache_size:
            # Remove oldest entry
            oldest_date = min(self.prediction_cache[model_name].keys())
            del self.prediction_cache[model_name][oldest_date]
    
    def _collect_predictions_for_training(self, meta_model_name: str,
                                         data: LazyDataFrame,
                                         start_date: datetime,
                                         end_date: datetime) -> Dict[str, pd.DataFrame]:
        """
        Collect historical predictions for meta model training.
        
        Args:
            meta_model_name: Name of meta model being trained
            data: Market data
            start_date: Training start date
            end_date: Training end date
            
        Returns:
            Dict mapping dependency model names to their historical predictions
        """
        meta_model = self.models[meta_model_name]
        
        if not hasattr(meta_model, 'required_predictions'):
            return {}
        
        required = meta_model.required_predictions
        
        self.logger.info(
            f"Collecting historical predictions for {meta_model_name} "
            f"from dependencies: {required}"
        )
        
        # Generate date range
        dates = pd.date_range(start=start_date, end=end_date, freq='D')
        
        # Only use dates that exist in data
        available_dates = data.index.get_level_values(0).unique()
        dates = [d for d in dates if d in available_dates]
        
        # Collect predictions
        predictions = {dep: [] for dep in required}
        
        for date in dates:
            for dep_name in required:
                if dep_name not in self.models:
                    raise ValueError(
                        f"Dependency model '{dep_name}' not found in engine"
                    )
                
                dep_model = self.models[dep_name]
                
                try:
                    pred = dep_model.predict(data, date, allow_retrain=True)
                    pred = pred.copy()
                    pred['date'] = date
                    predictions[dep_name].append(pred)
                except Exception as e:
                    self.logger.warning(
                        f"Error collecting prediction from {dep_name} for {date.date()}: {e}"
                    )
        
        # Combine predictions
        result = {}
        for dep_name, pred_list in predictions.items():
            if pred_list:
                combined = pd.concat(pred_list, ignore_index=True)
                # Create proper multi-index
                if 'date' in combined.columns and len(combined) > 0:
                    combined = combined.set_index(['date', combined.index])
                    combined.index.names = ['date', 'ticker']
                result[dep_name] = combined
            else:
                result[dep_name] = pd.DataFrame()
        
        return result
    
    def clear_cache(self, model_name: Optional[str] = None) -> None:
        """
        Clear prediction cache.
        
        Args:
            model_name: If provided, clear only this model's cache
        """
        if model_name:
            if model_name in self.prediction_cache:
                self.prediction_cache[model_name].clear()
                self.logger.info(f"Cleared cache for {model_name}")
        else:
            self.prediction_cache.clear()
            self.logger.info("Cleared all prediction caches")
    
    def get_cache_stats(self) -> Dict:
        """Get cache statistics."""
        stats = {}
        
        for model_name in self.models:
            if model_name in self.prediction_cache:
                cache = self.prediction_cache[model_name]
                stats[model_name] = {
                    'num_cached_dates': len(cache),
                    'date_range': (
                        min(cache.keys()).date() if cache else None,
                        max(cache.keys()).date() if cache else None
                    )
                }
            else:
                stats[model_name] = {'num_cached_dates': 0}
        
        return stats
    
    def get_performance_stats(self) -> Dict:
        """Get performance statistics."""
        stats = {}
        
        for model_name, times in self.prediction_times.items():
            if times:
                stats[model_name] = {
                    'avg_prediction_time': np.mean(times),
                    'total_predictions': len(times),
                    'min_time': np.min(times),
                    'max_time': np.max(times)
                }
            else:
                stats[model_name] = {
                    'avg_prediction_time': 0,
                    'total_predictions': 0
                }
        
        return stats
    
    def save_engine_state(self, path: str) -> None:
        """
        Save engine state and all model states.
        
        Args:
            path: Directory path to save to
        """
        save_dir = Path(path)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger.info(f"Saving engine state to {save_dir}")
        
        # Save each model
        for name, model in self.models.items():
            model_path = save_dir / f"{name}.pkl"
            try:
                model.save_state(str(model_path))
            except Exception as e:
                self.logger.error(f"Failed to save {name}: {e}")
        
        # Save engine configuration
        engine_config = {
            'model_names': list(self.models.keys()),
            'dependencies': self.dependencies,
            'execution_order': self.execution_order,
            'config': self.config
        }
        
        config_path = save_dir / 'engine_config.json'
        with open(config_path, 'w') as f:
            json.dump(engine_config, f, indent=2, default=str)
        
        self.logger.info("Engine state saved successfully")
    
    def load_engine_state(self, path: str) -> None:
        """
        Load engine state and all model states.
        
        Args:
            path: Directory path to load from
        """
        load_dir = Path(path)
        
        if not load_dir.exists():
            raise ValueError(f"Path does not exist: {load_dir}")
        
        self.logger.info(f"Loading engine state from {load_dir}")
        
        # Load engine configuration
        config_path = load_dir / 'engine_config.json'
        with open(config_path, 'r') as f:
            engine_config = json.load(f)
        
        self.dependencies = engine_config['dependencies']
        self.execution_order = engine_config['execution_order']
        
        # Load each model (requires model instances to already exist)
        for model_name in engine_config['model_names']:
            if model_name in self.models:
                model_path = load_dir / f"{model_name}.pkl"
                if model_path.exists():
                    try:
                        self.models[model_name].load_state(str(model_path))
                        self.logger.info(f"Loaded {model_name}")
                    except Exception as e:
                        self.logger.error(f"Failed to load {model_name}: {e}")
                else:
                    self.logger.warning(f"State file not found for {model_name}")
        
        self.logger.info("Engine state loaded successfully")
    
    def visualize_dependency_graph(self, output_path: Optional[str] = None) -> str:
        """
        Create a visualization of the model dependency graph.
        
        Args:
            output_path: Optional path to save visualization
            
        Returns:
            DOT format string
        """
        dot_lines = ['digraph ModelEngine {']
        dot_lines.append('    rankdir=LR;')
        dot_lines.append('    node [shape=box, style=rounded];')
        
        # Add nodes
        for model_name in self.models:
            model = self.models[model_name]
            model_type = getattr(model, 'model_category', 'unknown')
            
            # Color by type
            color = {
                'trend_following': 'lightblue',
                'mean_reversion': 'lightgreen',
                'baseline': 'lightgray',
                'unknown': 'white'
            }.get(model_type, 'white')
            
            dot_lines.append(
                f'    "{model_name}" [fillcolor={color}, style="rounded,filled"];'
            )
        
        # Add edges
        for model_name, deps in self.dependencies.items():
            for dep in deps:
                if dep in self.models:
                    dot_lines.append(f'    "{dep}" -> "{model_name}";')
        
        dot_lines.append('}')
        
        dot_str = '\n'.join(dot_lines)
        
        # Save if path provided
        if output_path:
            with open(output_path, 'w') as f:
                f.write(dot_str)
            self.logger.info(f"Dependency graph saved to {output_path}")
        
        return dot_str
    
    def get_summary(self) -> Dict:
        """Get engine summary statistics."""
        return {
            'num_models': len(self.models),
            'execution_order': self.execution_order,
            'cache_stats': self.get_cache_stats(),
            'performance_stats': self.get_performance_stats(),
            'dependencies': self.dependencies
        }


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def create_engine_from_config(config: Dict) -> ModelEngine:
    """
    Create a model engine from configuration dictionary.
    
    Args:
        config: Configuration with models and dependencies
        
    Returns:
        Configured ModelEngine instance
    """
    engine = ModelEngine(config.get('engine_config', {}))
    
    # Import model factory
    from model_module import ModelFactory, ModelConfig
    
    # Add models
    for model_config in config.get('models', []):
        # Create ModelConfig
        mc = ModelConfig(
            name=model_config['name'],
            model_type=model_config['type'],
            lookback_history=model_config['lookback_history'],
            training_history=model_config['training_history'],
            retrain_frequency=model_config['retrain_frequency'],
            warm_start=model_config.get('warm_start', False),
            save_path=model_config.get('save_path'),
            parameters=model_config.get('parameters', {})
        )
        
        # Create model
        model = ModelFactory.create(model_config['class'], mc)
        
        # Add to engine
        engine.add_model(
            model_config['name'],
            model,
            model_config.get('dependencies', [])
        )
    
    return engine


def compare_engine_results(results1: Dict[str, pd.DataFrame],
                          results2: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Compare results from two engine runs.
    
    Args:
        results1: First engine results
        results2: Second engine results
        
    Returns:
        DataFrame with comparison metrics
    """
    comparison = []
    
    for model_name in set(results1.keys()) | set(results2.keys()):
        row = {'model': model_name}
        
        if model_name in results1:
            pred1 = results1[model_name]
            row['predictions_1'] = len(pred1)
            row['buy_signals_1'] = (pred1['signal'] == 1).sum() if not pred1.empty else 0
            row['sell_signals_1'] = (pred1['signal'] == -1).sum() if not pred1.empty else 0
        else:
            row['predictions_1'] = 0
            row['buy_signals_1'] = 0
            row['sell_signals_1'] = 0
        
        if model_name in results2:
            pred2 = results2[model_name]
            row['predictions_2'] = len(pred2)
            row['buy_signals_2'] = (pred2['signal'] == 1).sum() if not pred2.empty else 0
            row['sell_signals_2'] = (pred2['signal'] == -1).sum() if not pred2.empty else 0
        else:
            row['predictions_2'] = 0
            row['buy_signals_2'] = 0
            row['sell_signals_2'] = 0
        
        # Check if predictions match
        if model_name in results1 and model_name in results2:
            if not results1[model_name].empty and not results2[model_name].empty:
                row['predictions_match'] = results1[model_name].equals(results2[model_name])
            else:
                row['predictions_match'] = results1[model_name].empty == results2[model_name].empty
        else:
            row['predictions_match'] = False
        
        comparison.append(row)
    
    return pd.DataFrame(comparison)

# --- END ---

# === MODULE: models/base.py ===
# --- START ---
"""
Updated base.py - ModelBase with LazyDataFrame Support
==============================================================

Models can now work with LazyDataFrames.
Features are computed on-demand when accessed.
"""

import numpy as np
import pandas as pd
import logging
from abc import ABC, abstractmethod
from typing import Dict, Optional, Tuple, Any, List, Union
from datetime import datetime, timedelta
from pathlib import Path
import pickle

from Quant.config.types import ModelInstanceConfig
from Quant.data.lazy_data import LazyDataFrame


class ModelBase(ABC):
    """Abstract base class for all models with lazy feature support."""
    
    def __init__(self, config: ModelInstanceConfig):
        self.config = config
        self.name = config.name
        self.is_trained = False
        self.training_window_start = None
        self.training_window_end = None
        self.logger = logging.getLogger(f"{__name__}.{self.name}")
    
    @abstractmethod
    def train(self, data: LazyDataFrame,
              start_date: datetime, end_date: datetime, **kwargs) -> None:
        """Train the model on given data."""
        pass
    
    @abstractmethod
    def predict(self, data: LazyDataFrame,
                date: datetime, allow_retrain: bool = True) -> pd.DataFrame:
        """Make predictions for given date."""
        pass
    
    @abstractmethod
    def _train_implementation(self, data: LazyDataFrame,
                            start_date: datetime, end_date: datetime) -> None:
        """Actual training logic (implemented by subclasses)."""
        pass
    
    @abstractmethod
    def _predict_implementation(self, data: LazyDataFrame,
                               date: datetime) -> pd.DataFrame:
        """Actual prediction logic (implemented by subclasses)."""
        pass
    
    def get_required_features(self) -> List[str]:
        """
        Get list of features required by this model.
        
        Returns:
            List of feature names needed for training/prediction.
            Base implementation returns basic OHLCV columns.
            Subclasses should override to specify additional features.
        """
        # Default: basic OHLCV data
        return ['open', 'high', 'low', 'close', 'volume']
    
    
    def get_config(self) -> Dict:
        """Get model configuration."""
        return {
            'name': self.config.name,
            'type': self.config.type,
            'lookback_history': self.config.lookback_history,
            'training_history': self.config.training_history,
            'retrain_frequency': self.config.retrain_frequency,
            'parameters': self.config.parameters
        }
    
    @abstractmethod
    def get_hyperparameter_space(self) -> Dict:
        """Get hyperparameter search space definition."""
        pass
    
    def save_state(self, path: Optional[str] = None) -> None:
        """Save model state."""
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
        
        self.logger.info(f"Model state saved to {save_path}")
    
    def load_state(self, path: Optional[str] = None) -> None:
        """Load model state."""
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
        
        self.logger.info(f"Model state loaded from {load_path}")
    
    @abstractmethod
    def _get_model_state(self) -> Dict:
        """Get model-specific state for serialization."""
        pass
    
    @abstractmethod
    def _set_model_state(self, state: Dict) -> None:
        """Set model-specific state from serialization."""
        pass
    
    @property
    def lookback_history(self) -> int:
        """Days of historical data needed for prediction."""
        return self.config.lookback_history
    
    @property
    def training_history(self) -> int:
        """Days of data needed for training."""
        return self.config.training_history
    
    @property
    def retrain_frequency(self) -> int:
        """Days between retraining."""
        return self.config.retrain_frequency
    
    @property
    def valid_training_window(self) -> Tuple[Optional[datetime], Optional[datetime]]:
        """Current valid training window."""
        return self.training_window_start, self.training_window_end
    
    def _check_retrain_needed(self, date: datetime) -> bool:
        """Check if retraining is needed for given date."""
        if not self.is_trained:
            return True
        
        if self.training_window_end is None:
            return True
        
        # Check if date is beyond valid window
        days_since_training = (date - self.training_window_end).days
        return days_since_training > self.retrain_frequency
    
    def _validate_data(self, data: LazyDataFrame,
                      min_days: int) -> None:
        """Validate data has sufficient history."""
        dates = data.index.get_level_values(0).unique()
        
        if len(dates) < min_days:
            raise ValueError(
                f"Insufficient data: {len(dates)} days provided, "
                f"{min_days} days required"
            )


class BaseModel(ModelBase):
    """Abstract class for base models (trend/mean-reversion) with lazy features."""
    
    def __init__(self, config: ModelInstanceConfig):
        super().__init__(config)
        self.model_category = config.category or None
    
    def train(self, data: LazyDataFrame,
              start_date: datetime, end_date: datetime, **kwargs) -> None:
        """Train base model."""
        
        # Validate data quantity
        required_days = self.lookback_history + self.training_history
        self._validate_data(data, required_days)
        
        self.logger.info(f"Training {self.name} from {start_date.date()} to {end_date.date()}")
        
        data.ensure_features(self.get_required_features())
        
        # Call implementation
        self._train_implementation(data, start_date, end_date)
        
        # Update state
        self.is_trained = True
        self.training_window_start = start_date
        self.training_window_end = end_date
        
        # Save if configured
        if self.config.warm_start and self.config.save_path:
            self.save_state()
        
        self.logger.info(f"Training complete")
    
    def predict(self, data: LazyDataFrame,
                date: datetime, allow_retrain: bool = True) -> pd.DataFrame:
        """Make predictions."""
        
        data.ensure_features(self.get_required_features())
        
        # Check if retraining needed
        if allow_retrain and self._check_retrain_needed(date):
            self.logger.info(f"Retraining {self.name} for date {date.date()}")
            
            # Calculate training window
            train_end = date - timedelta(days=1)
            train_start = train_end - timedelta(days=self.training_history)
            
            self.train(data, train_start, train_end)
        
        if not self.is_trained:
            raise ValueError(f"Model {self.name} not trained and retraining disabled")
        
        # Validate sufficient data
        self._validate_data(data, self.lookback_history)
        
        # Call implementation
        result = self._predict_implementation(data, date)
        
        # Ensure correct format
        if not all(col in result.columns for col in ['signal', 'confidence']):
            raise ValueError("Prediction must return 'signal' and 'confidence' columns")
        
        # Validate signal values
        result['signal'] = result['signal'].clip(-1, 1).astype(int)
        result['confidence'] = result['confidence'].clip(0, 1)
        
        return result


class AuxiliaryModel(ModelBase):
    """Abstract class for auxiliary models (volatility, regime, etc.) with lazy features."""
    
    def __init__(self, config: ModelInstanceConfig):
        super().__init__(config)
        self.prediction_type = None
    
    def train(self, data: LazyDataFrame,
              start_date: datetime, end_date: datetime, **kwargs) -> None:
        """Train auxiliary model."""
        
        required_days = self.lookback_history + self.training_history
        self._validate_data(data, required_days)
        
        self._train_implementation(data, start_date, end_date)
        
        self.is_trained = True
        self.training_window_start = start_date
        self.training_window_end = end_date
        
        if self.config.warm_start and self.config.save_path:
            self.save_state()
    
    def predict(self, data: LazyDataFrame,
                date: datetime, allow_retrain: bool = True) -> pd.DataFrame:
        """Make auxiliary predictions."""
        
        if allow_retrain and self._check_retrain_needed(date):
            train_end = date - timedelta(days=1)
            train_start = train_end - timedelta(days=self.training_history)
            
            self.train(data, train_start, train_end)
        
        if not self.is_trained:
            raise ValueError(f"Model {self.name} not trained")
        
        self._validate_data(data, self.lookback_history)
        
        return self._predict_implementation(data, date)


class MetaModel(ModelBase):
    """Abstract class for meta models with lazy features."""
    
    def __init__(self, config: ModelInstanceConfig):
        super().__init__(config)
        self.required_predictions = config.auxiliary_dependencies or []
    
    def train(self, data: LazyDataFrame,
              start_date: datetime, end_date: datetime,
              predictions: Dict[str, pd.DataFrame], **kwargs) -> None:
        """Train meta model on historical predictions."""
        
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
    
    def predict(self, data: LazyDataFrame,
                date: datetime, current_predictions: Dict[str, pd.DataFrame],
                allow_retrain: bool = True) -> pd.DataFrame:
        """Make meta predictions based on current model predictions."""
        
        if allow_retrain and self._check_retrain_needed(date):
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
    def _predict_implementation(self, data: LazyDataFrame,
                               date: datetime,
                               current_predictions: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Meta model prediction implementation."""
        pass
# --- END ---
