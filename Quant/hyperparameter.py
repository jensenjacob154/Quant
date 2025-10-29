"""
Hyperparameter Tuner - Uses Unified TuningConfig
=================================================

Now uses the TuningConfig dataclass from config module exclusively.
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Optional, Tuple, Any, Union, Type
from datetime import datetime, timedelta
from dataclasses import dataclass
from pathlib import Path
import pickle
import json

import optuna
from optuna.samplers import TPESampler, RandomSampler, GridSampler, CmaEsSampler
from optuna.pruners import MedianPruner, SuccessiveHalvingPruner


# Import unified config classes
from Quant.config.types import TuningConfig


# ============================================================================
# HYPERPARAMETER SPACE DEFINITION
# ============================================================================

@dataclass
class HyperparameterSpace:
    """Definition of a hyperparameter search space"""
    name: str
    type: str  # 'int', 'float', 'categorical'
    range: Optional[List] = None
    values: Optional[List] = None
    default: Any = None
    step: Optional[float] = None
    log: bool = False
    description: str = ""
    
    def suggest(self, trial: optuna.Trial) -> Any:
        """Suggest value from this hyperparameter space"""
        if self.type == 'int':
            return trial.suggest_int(
                self.name,
                self.range[0],
                self.range[1],
                step=self.step or 1,
                log=self.log
            )
        elif self.type == 'float':
            return trial.suggest_float(
                self.name,
                self.range[0],
                self.range[1],
                step=self.step,
                log=self.log
            )
        elif self.type == 'categorical':
            return trial.suggest_categorical(self.name, self.values)
        else:
            raise ValueError(f"Unknown hyperparameter type: {self.type}")


# ============================================================================
# EARLY STOPPING
# ============================================================================

class EarlyStoppingChecker:
    """Check early stopping conditions during optimization"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.enabled = config.get('enabled', False)
        self.conditions = config.get('conditions', [])
        self.logger = logging.getLogger(__name__)
    
    def should_stop(self, backtest_result, trial_number: int) -> Tuple[bool, str]:
        """Check if trial should be stopped early"""
        if not self.enabled:
            return False, ""
        
        for condition in self.conditions:
            condition_type = condition.get('type')
            
            if condition_type == 'null_prediction_rate':
                threshold = condition.get('threshold', 0.8)
                trades = backtest_result.get_trades()
                total_days = len(backtest_result.get_portfolio_history())
                trade_rate = len(trades) / total_days if total_days > 0 else 0
                
                if trade_rate < (1 - threshold):
                    return True, f"Null prediction rate > {threshold*100}%"
            
            elif condition_type == 'baseline_underperformance':
                baseline = condition.get('baseline', 'buy_and_hold')
                threshold = condition.get('threshold', -0.2)
                metrics = backtest_result.get_metrics(['total_return'])
                
                if metrics['total_return'] < threshold:
                    return True, f"Underperforming baseline by >{abs(threshold)*100}%"
            
            elif condition_type == 'sharpe_ratio':
                threshold = condition.get('threshold', -0.5)
                metrics = backtest_result.get_metrics(['sharpe_ratio'])
                
                if metrics['sharpe_ratio'] < threshold:
                    return True, f"Sharpe ratio < {threshold}"
        
        return False, ""


# ============================================================================
# HYPERPARAMETER TUNER
# ============================================================================

class HyperparameterTuner:
    """
    Main hyperparameter tuning engine using unified TuningConfig
    """
    
    def __init__(self, config: Union[TuningConfig, Dict]):
        """
        Initialize hyperparameter tuner
        
        Args:
            config: TuningConfig dataclass or dict
        """
        # Convert dict to TuningConfig if needed
        if isinstance(config, dict):
            self.config = TuningConfig(**config)
        else:
            self.config = config
        
        self.logger = logging.getLogger(__name__)
        
        # Extract tuning settings
        tuning = self.config.tuning
        self.n_trials = tuning.get('n_trials', 100)
        self.timeout_hours = tuning.get('timeout_hours')
        self.n_jobs = tuning.get('n_jobs', 1)
        self.sampler_name = tuning.get('sampler', 'TPESampler')
        self.sampler_params = tuning.get('sampler_params', {'seed': 42})
        self.pruner_name = tuning.get('pruner')
        self.pruner_params = tuning.get('pruner_params', {})
        
        # Extract optimization settings
        optimization = self.config.optimization
        self.optimization_metric = optimization.get('metric', 'sharpe_ratio')
        self.optimization_direction = optimization.get('direction', 'maximize')
        self.multi_objective = optimization.get('multi_objective')
        
        # Create sampler and pruner
        self.sampler = self._create_sampler()
        self.pruner = self._create_pruner()
        
        # Early stopping
        self.early_stopping = EarlyStoppingChecker(self.config.early_stopping)
        
        # Results storage
        self.study: Optional[optuna.Study] = None
        self.best_params: Optional[Dict] = None
        self.best_score: Optional[float] = None
        
        self.logger.info(
            f"Tuner initialized: {self.n_trials} trials, "
            f"metric={self.optimization_metric}, sampler={self.sampler_name}"
        )
    
    def _create_sampler(self) -> optuna.samplers.BaseSampler:
        """Create Optuna sampler from config"""
        params = self.sampler_params.copy()
        
        if self.sampler_name == 'TPESampler':
            return TPESampler(**params)
        elif self.sampler_name == 'RandomSampler':
            return RandomSampler(**params)
        elif self.sampler_name == 'GridSampler':
            return GridSampler(**params)
        elif self.sampler_name == 'CmaEsSampler':
            return CmaEsSampler(**params)
        else:
            self.logger.warning(f"Unknown sampler {self.sampler_name}, using TPE")
            return TPESampler(**params)
    
    def _create_pruner(self) -> Optional[optuna.pruners.BasePruner]:
        """Create Optuna pruner from config"""
        if self.pruner_name is None:
            return None
        
        params = self.pruner_params.copy()
        
        if self.pruner_name == 'MedianPruner':
            return MedianPruner(**params)
        elif self.pruner_name == 'SuccessiveHalvingPruner':
            return SuccessiveHalvingPruner(**params)
        else:
            self.logger.warning(f"Unknown pruner {self.pruner_name}")
            return None
    
    def get_hyperparameter_spaces(self) -> Dict[str, HyperparameterSpace]:
        """Parse hyperparameter space from config"""
        hp_spaces = {}
        
        for name, hp_config in self.config.hyperparameters.items():
            hp_spaces[name] = HyperparameterSpace(
                name=name,
                type=hp_config['type'],
                range=hp_config.get('range'),
                values=hp_config.get('values'),
                default=hp_config.get('default'),
                step=hp_config.get('step'),
                log=hp_config.get('log', False),
                description=hp_config.get('description', '')
            )
        
        return hp_spaces
    
    def tune(self, model_class, data_chunks: Tuple[List[pd.DataFrame], List[pd.DataFrame]],
             backtest_config: Dict) -> 'TuningResult':
        """
        Tune hyperparameters for a single model
        
        Args:
            model_class: Model class to instantiate
            data_chunks: (train_chunks, test_chunks) tuple
            backtest_config: Backtest configuration
            
        Returns:
            TuningResult object
        """
        from Quant.config.types import ModelInstanceConfig
        from Quant.backtest import Backtester
        
        train_chunks, test_chunks = data_chunks
        base_config = self.config.base_model
        
        self.logger.info(
            f"Starting tuning: {len(train_chunks)} train chunks, "
            f"{len(test_chunks)} test chunks"
        )
        
        # Parse hyperparameter space
        hp_spaces = self.get_hyperparameter_spaces()
        
        # Objective function
        def objective(trial):
            # Suggest hyperparameters
            params = base_config.get('parameters', {}).copy()
            suggested_params = {}
            
            for name, hp_space in hp_spaces.items():
                suggested_params[name] = hp_space.suggest(trial)
            
            params.update(suggested_params)
            trial.set_user_attr('suggested_params', suggested_params)
            
            # Evaluate on training chunks
            train_scores = []
            
            for i, train_chunk in enumerate(train_chunks):
                try:
                    # Create model
                    model_config = ModelInstanceConfig(
                        name=f"trial_{trial.number}_chunk_{i}",
                        type=base_config.get('type', 'base'),
                        class_name=base_config.get('class_name', ''),
                        lookback_history=base_config.get('lookback_history', 50),
                        training_history=base_config.get('training_history', 252),
                        retrain_frequency=base_config.get('retrain_frequency', 21),
                        parameters=params
                    )
                    
                    model = model_class(model_config)
                    
                    # Train model
                    dates = train_chunk.index.get_level_values(0).unique()
                    train_start = dates[0]
                    train_end = dates[len(dates)//2]
                    test_start = train_end + timedelta(days=1)
                    test_end = dates[-1]
                    
                    model.train(train_chunk, train_start, train_end)
                    
                    # Run backtest
                    backtester = Backtester(backtest_config)
                    result = backtester.run(model, train_chunk, test_start, test_end)
                    
                    # Check early stopping
                    should_stop, reason = self.early_stopping.should_stop(result, trial.number)
                    if should_stop:
                        self.logger.info(f"Trial {trial.number} stopped early: {reason}")
                        raise optuna.TrialPruned(f"Early stopping: {reason}")
                    
                    # Get metric
                    metrics = result.get_metrics([self.optimization_metric])
                    score = metrics[self.optimization_metric]
                    
                    if np.isnan(score):
                        score = -np.inf if self.optimization_direction == 'maximize' else np.inf
                    
                    train_scores.append(score)
                    trial.report(np.mean(train_scores), i)
                    
                    if trial.should_prune():
                        raise optuna.TrialPruned()
                
                except optuna.TrialPruned:
                    raise
                except Exception as e:
                    self.logger.error(f"Error in trial {trial.number}, chunk {i}: {e}")
                    train_scores.append(-np.inf if self.optimization_direction == 'maximize' else np.inf)
            
            avg_train_score = np.mean(train_scores)
            trial.set_user_attr('train_score', avg_train_score)
            
            return avg_train_score
        
        # Create study
        self.study = optuna.create_study(
            direction=self.optimization_direction,
            sampler=self.sampler,
            pruner=self.pruner
        )
        
        # Run optimization
        timeout = self.timeout_hours * 3600 if self.timeout_hours else None
        
        self.study.optimize(
            objective,
            n_trials=self.n_trials,
            timeout=timeout,
            n_jobs=self.n_jobs,
            show_progress_bar=True
        )
        
        # Get best parameters
        self.best_params = self.study.best_params
        self.best_score = self.study.best_value
        
        self.logger.info(f"Optimization complete. Best score: {self.best_score:.4f}")
        
        # Evaluate on test set
        test_scores = self._evaluate_on_test_set(
            model_class, test_chunks, base_config, self.best_params, backtest_config
        )
        
        # Create result
        result = TuningResult(
            study=self.study,
            best_params=self.best_params,
            best_score=self.best_score,
            test_scores=test_scores,
            config=self.config,
            hyperparameter_space=self.config.hyperparameters
        )
        
        return result
    
    def _evaluate_on_test_set(self, model_class, test_chunks: List[pd.DataFrame],
                              base_config: Dict, best_params: Dict,
                              backtest_config: Dict) -> List[float]:
        """Evaluate best parameters on test set"""
        from Quant.config.types import ModelInstanceConfig
        from Quant.backtest import Backtester
        
        test_scores = []
        
        for test_chunk in test_chunks:
            try:
                params = base_config.get('parameters', {}).copy()
                params.update(best_params)
                
                model_config = ModelInstanceConfig(
                    name="best_model_test",
                    type=base_config.get('type', 'base'),
                    class_name=base_config.get('class_name', ''),
                    lookback_history=base_config.get('lookback_history', 50),
                    training_history=base_config.get('training_history', 252),
                    retrain_frequency=base_config.get('retrain_frequency', 21),
                    parameters=params
                )
                
                model = model_class(model_config)
                
                dates = test_chunk.index.get_level_values(0).unique()
                train_start = dates[0]
                train_end = dates[len(dates)//2]
                test_start = train_end + timedelta(days=1)
                test_end = dates[-1]
                
                model.train(test_chunk, train_start, train_end)
                
                backtester = Backtester(backtest_config)
                result = backtester.run(model, test_chunk, test_start, test_end)
                
                metrics = result.get_metrics([self.optimization_metric])
                test_scores.append(metrics[self.optimization_metric])
            
            except Exception as e:
                self.logger.error(f"Error evaluating on test chunk: {e}")
                test_scores.append(np.nan)
        
        return test_scores


# ============================================================================
# TUNING RESULT
# ============================================================================

class TuningResult:
    """Results from hyperparameter tuning"""
    
    def __init__(self, study: optuna.Study, best_params: Dict,
                 best_score: Union[float, Tuple], test_scores: List[float],
                 config: TuningConfig, hyperparameter_space: Dict):
        """Initialize tuning result"""
        self.study = study
        self.best_params = best_params
        self.best_score = best_score
        self.test_scores = test_scores
        self.config = config
        self.hyperparameter_space = hyperparameter_space
        self.logger = logging.getLogger(__name__)
    
    def get_best_config(self) -> Dict:
        """Get configuration with best parameters"""
        return {
            'parameters': self.best_params,
            'training_score': self.best_score,
            'test_scores': self.test_scores,
            'test_score_mean': np.mean(self.test_scores) if self.test_scores else None,
            'test_score_std': np.std(self.test_scores) if self.test_scores else None
        }
    
    def save(self, output_path: str):
        """Save tuning result to JSON"""
        output_data = {
            'best_params': self.best_params,
            'best_score': self.best_score,
            'test_scores': self.test_scores,
            'config_name': self.config.name,
            'optimization_metric': self.config.optimization['metric'],
            'n_trials': len(self.study.trials),
            'hyperparameter_space': self.hyperparameter_space,
            'trials': self.study.trials_dataframe().to_dict('records')
        }
        
        with open(output_path, 'w') as f:
            json.dump(output_data, f, indent=2, default=str)
        
        self.logger.info(f"Saved tuning result to {output_path}")

def create_default_tuning_config(
    model_name: str,
    base_model_config: Dict,
    hyperparameter_space: Dict,
    n_trials: int = 100,
    metric: str = 'sharpe_ratio',
    direction: str = 'maximize'
) -> TuningConfig:
    """
    Create a TuningConfig with sensible defaults
    
    Args:
        model_name: Name of the model being tuned
        base_model_config: Base model configuration
        hyperparameter_space: Hyperparameter definitions
        n_trials: Number of optimization trials
        metric: Metric to optimize
        direction: 'maximize' or 'minimize'
        
    Returns:
        TuningConfig instance
    """
    return TuningConfig(
        name=f"{model_name}_tuning",
        description=f"Hyperparameter tuning for {model_name}",
        base_model=base_model_config,
        hyperparameters=hyperparameter_space,
        tuning={
            'n_trials': n_trials,
            'sampler': 'TPESampler',
            'sampler_params': {'seed': 42}
        },
        optimization={
            'metric': metric,
            'direction': direction
        }
    )


def create_early_stopping_config(
    null_prediction_threshold: float = 0.8,
    baseline_underperformance_threshold: float = -0.2,
    min_sharpe_ratio: float = -0.5,
    min_trades: int = 10,
    max_consecutive_losses: int = 20
) -> Dict:
    """
    Create early stopping configuration
    
    Args:
        null_prediction_threshold: Max fraction of null predictions
        baseline_underperformance_threshold: Min performance vs baseline
        min_sharpe_ratio: Minimum acceptable Sharpe ratio
        min_trades: Minimum number of trades required
        max_consecutive_losses: Maximum consecutive losing trades
        
    Returns:
        Early stopping configuration dict
    """
    return {
        'enabled': True,
        'conditions': [
            {
                'type': 'null_prediction_rate',
                'threshold': null_prediction_threshold
            },
            {
                'type': 'baseline_underperformance',
                'baseline': 'buy_and_hold',
                'threshold': baseline_underperformance_threshold
            },
            {
                'type': 'sharpe_ratio',
                'threshold': min_sharpe_ratio
            },
            {
                'type': 'insufficient_trades',
                'min_trades': min_trades
            },
            {
                'type': 'consecutive_losses',
                'threshold': max_consecutive_losses
            }
        ]
    }
