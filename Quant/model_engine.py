"""
Model Engine - Updated with ConfigManager Integration
=====================================================

Orchestrates multiple models with dependency management, using
ConfigManager for all configuration operations.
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
from Quant.config.manager import ConfigManager
from Quant.config.types import EngineConfig, ModelInstanceConfig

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
    - Full ConfigManager integration
    """
    
    def __init__(self, config: Optional[EngineConfig] = None,
                 config_path: Optional[str] = None,
                 config_manager: Optional[ConfigManager] = None):
        """
        Initialize model engine.
        
        Args:
            config: EngineConfig dataclass instance
            config_path: Path to engine config file (loaded via ConfigManager)
            config_manager: ConfigManager instance (creates new if not provided)
        """
        # Initialize ConfigManager
        self.config_manager = config_manager or ConfigManager()
        
        # Load configuration
        if config_path:
            # Load from file using ConfigManager
            config_dict = self.config_manager.load_config(config_path)
            self.config = EngineConfig(**config_dict)
        elif config:
            # Use provided config
            self.config = config
        else:
            # Create minimal default config
            self.config = EngineConfig(
                name="default_engine",
                version="1.0.0",
                description="Default model engine"
            )
        
        # Model storage
        self.models: Dict[str, Any] = {}  # name -> ModelBase instance
        self.model_configs: Dict[str, ModelInstanceConfig] = {}  # name -> ModelInstanceConfig
        self.dependencies: Dict[str, List[str]] = {}  # name -> list of dependency names
        self.execution_order: List[str] = []
        
        # Extract execution settings from config
        execution = self.config.execution or {}
        self.parallel_execution = execution.get('parallel_models', False)
        self.save_intermediate = execution.get('save_intermediate', False)
        
        # Prediction cache
        cache_config = execution.get('cache', {})
        self.cache_enabled = cache_config.get('enabled', True)
        self.max_cache_size = cache_config.get('max_size', 1000)
        self.prediction_cache: Dict[str, Dict[datetime, pd.DataFrame]] = defaultdict(dict)
        
        # Performance tracking
        self.prediction_times: Dict[str, List[float]] = defaultdict(list)
        
        # Monitoring settings
        monitoring = self.config.monitoring or {}
        self.enable_monitoring = monitoring.get('enabled', False)
        self.log_predictions = monitoring.get('log_predictions', False)
        
        self.logger = logging.getLogger(__name__)
        self.logger.info(f"Model engine '{self.config.name}' initialized")
    
    @classmethod
    def from_config_file(cls, config_path: str,
                        config_manager: Optional[ConfigManager] = None) -> 'ModelEngine':
        """
        Create ModelEngine from configuration file.
        
        Args:
            config_path: Path to engine config YAML
            config_manager: Optional ConfigManager instance
            
        Returns:
            Configured ModelEngine instance
        """
        return cls(config_path=config_path, config_manager=config_manager)
    
    def add_model(self, name: str, model: Any,
                  config: Optional[ModelInstanceConfig] = None,
                  dependencies: Optional[List[str]] = None) -> None:
        """
        Add a model to the engine.
        
        Args:
            name: Unique model name
            model: ModelBase instance
            config: ModelInstanceConfig for this model
            dependencies: List of model names this model depends on
        """
        if name in self.models:
            raise ValueError(f"Model '{name}' already exists in engine")
        
        self.models[name] = model
        
        # Store model config
        if config:
            self.model_configs[name] = config
        elif hasattr(model, 'config'):
            self.model_configs[name] = model.config
        
        # Set dependencies
        if dependencies is not None:
            self.dependencies[name] = dependencies
        elif config and config.auxiliary_dependencies:
            self.dependencies[name] = config.auxiliary_dependencies
        else:
            self.dependencies[name] = []
        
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
    
    def add_model_from_config(self, model_config_path: str,
                            model_instance: Any) -> None:
        """
        Add a model using configuration from file.
        
        Args:
            model_config_path: Path to model config YAML
            model_instance: Instantiated model object
        """
        # Load model config using ConfigManager
        config = self.config_manager.load_config_as_dataclass(model_config_path)
        
        if not isinstance(config, ModelInstanceConfig):
            raise ValueError(
                f"Config at {model_config_path} is not a ModelInstanceConfig"
            )
        
        # Add model with loaded config
        self.add_model(
            name=config.name,
            model=model_instance,
            config=config,
            dependencies=config.auxiliary_dependencies
        )
    
    def load_models_from_engine_config(self) -> None:
        """
        Load all models defined in the engine configuration.
        Requires a model factory to instantiate models.
        """
        if not self.config.models:
            self.logger.warning("No models defined in engine config")
            return
        
        # Import model factory (assumes it exists)
        try:
            from Quant.models.factory import ModelFactory
        except ImportError:
            raise ImportError(
                "ModelFactory not found. Cannot auto-load models from config."
            )
        
        for model_dict in self.config.models:
            # Convert dict to ModelInstanceConfig if needed
            if isinstance(model_dict, dict):
                model_config = ModelInstanceConfig(**model_dict)
            else:
                model_config = model_dict
            
            type = model_config.class_name
            
            # Create model instance
            model = ModelFactory.create(type, model_config)
            
            # Add to engine
            self.add_model(
                name=model_config.name,
                model=model,
                config=model_config,
                dependencies=model_config.auxiliary_dependencies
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
        
        if name in self.model_configs:
            del self.model_configs[name]
        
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
    
    def get_model_config(self, name: str) -> Optional[ModelInstanceConfig]:
        """
        Get configuration for a specific model.
        
        Args:
            name: Model name
            
        Returns:
            ModelInstanceConfig instance or None
        """
        return self.model_configs.get(name)
    
    def get_model_names(self) -> List[str]:
        """Get all model names."""
        return list(self.models.keys())
    
    def get_execution_order(self) -> List[str]:
        """Get model execution order (topologically sorted)."""
        return self.execution_order.copy()
    
    def get_engine_config(self) -> EngineConfig:
        """Get the engine configuration."""
        return self.config
    
    def save_engine_config(self, output_path: str) -> None:
        """
        Save engine configuration to file.
        
        Args:
            output_path: Path to save config
        """
        self.config_manager.save_config(self.config, output_path)
        self.logger.info(f"Engine config saved to {output_path}")
    
    def update_engine_config(self, **kwargs) -> None:
        """
        Update engine configuration parameters.
        
        Args:
            **kwargs: Configuration parameters to update
        """
        for key, value in kwargs.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)
            else:
                self.logger.warning(f"Unknown config parameter: {key}")
    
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
                
                # Log if monitoring enabled
                if self.log_predictions:
                    self.logger.debug(
                        f"{model_name} prediction: "
                        f"{len(predictions)} signals ({elapsed:.3f}s)"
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
        
        # Save model configs
        for name, config in self.model_configs.items():
            config_path = save_dir / f"{name}_config.yaml"
            try:
                self.config_manager.save_config(config, str(config_path))
            except Exception as e:
                self.logger.error(f"Failed to save config for {name}: {e}")
        
        # Save engine configuration
        engine_config_path = save_dir / 'engine_config.yaml'
        self.config_manager.save_config(self.config, str(engine_config_path))
        
        # Save metadata
        metadata = {
            'model_names': list(self.models.keys()),
            'dependencies': self.dependencies,
            'execution_order': self.execution_order,
            'saved_at': datetime.now().isoformat()
        }
        
        metadata_path = save_dir / 'metadata.json'
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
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
        engine_config_path = load_dir / 'engine_config.yaml'
        if engine_config_path.exists():
            config_dict = self.config_manager.load_config(str(engine_config_path))
            self.config = EngineConfig(**config_dict)
        
        # Load metadata
        metadata_path = load_dir / 'metadata.json'
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        self.dependencies = metadata['dependencies']
        self.execution_order = metadata['execution_order']
        
        # Load each model (requires model instances to already exist)
        for model_name in metadata['model_names']:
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
                
                # Load model config
                config_path = load_dir / f"{model_name}_config.yaml"
                if config_path.exists():
                    try:
                        config = self.config_manager.load_config_as_dataclass(
                            str(config_path)
                        )
                        self.model_configs[model_name] = config
                    except Exception as e:
                        self.logger.error(f"Failed to load config for {model_name}: {e}")
        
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
            config = self.model_configs.get(model_name)
            
            # Get model category
            if config:
                model_type = config.category or config.type
            else:
                model_type = getattr(model, 'model_category', 'unknown')
            
            # Color by type
            color = {
                'trend_following': 'lightblue',
                'mean_reversion': 'lightgreen',
                'baseline': 'lightgray',
                'base': 'lightblue',
                'auxiliary': 'lightyellow',
                'meta': 'lightcoral',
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
            'name': self.config.name,
            'version': self.config.version,
            'num_models': len(self.models),
            'execution_order': self.execution_order,
            'cache_stats': self.get_cache_stats(),
            'performance_stats': self.get_performance_stats(),
            'dependencies': self.dependencies,
            'config': {
                'parallel_execution': self.parallel_execution,
                'cache_enabled': self.cache_enabled,
                'monitoring_enabled': self.enable_monitoring
            }
        }


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def create_engine_from_config(config_path: str,
                              config_manager: Optional[ConfigManager] = None) -> ModelEngine:
    """
    Create a model engine from configuration file.
    
    Args:
        config_path: Path to engine config file
        config_manager: Optional ConfigManager instance
        
    Returns:
        Configured ModelEngine instance
    """
    engine = ModelEngine.from_config_file(config_path, config_manager)
    engine.load_models_from_engine_config()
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
