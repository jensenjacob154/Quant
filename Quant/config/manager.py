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
