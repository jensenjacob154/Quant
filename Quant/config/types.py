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
