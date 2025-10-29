

"""
Abstract base classes for all model types.
"""

import numpy as np
import pandas as pd
import logging
from abc import ABC, abstractmethod
from typing import Dict, Optional, Tuple, Any
from datetime import datetime, timedelta
from pathlib import Path
import pickle

from Quant.config.types import ModelInstanceConfig


class ModelBase(ABC):
    """Abstract base class for all models."""
    
    def __init__(self, config: ModelInstanceConfig):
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
        Train the model on given data.
        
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
        Make predictions for given date.
        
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
        """Actual training logic (implemented by subclasses)."""
        pass
    
    @abstractmethod
    def _predict_implementation(self, data: pd.DataFrame,
                               date: datetime) -> pd.DataFrame:
        """Actual prediction logic (implemented by subclasses)."""
        pass
    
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
    
    def _validate_data(self, data: pd.DataFrame, min_days: int) -> None:
        """Validate data has sufficient history."""
        dates = data.index.get_level_values(0).unique()
        
        if len(dates) < min_days:
            raise ValueError(
                f"Insufficient data: {len(dates)} days provided, "
                f"{min_days} days required"
            )


class BaseModel(ModelBase):
    """Abstract class for base models (trend/mean-reversion)."""
    
    def __init__(self, config: ModelInstanceConfig):
        super().__init__(config)
        self.model_category = config.category or None  # 'trend_following' or 'mean_reversion'
    
    def train(self, data: pd.DataFrame, start_date: datetime,
              end_date: datetime, **kwargs) -> None:
        """Train base model."""
        # Validate data
        required_days = self.lookback_history + self.training_history
        self._validate_data(data, required_days)
        
        self.logger.info(f"Training {self.name} from {start_date.date()} to {end_date.date()}")
        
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
    
    def predict(self, data: pd.DataFrame, date: datetime,
                allow_retrain: bool = True) -> pd.DataFrame:
        """Make predictions."""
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
    """Abstract class for auxiliary models (volatility, regime, etc.)."""
    
    def __init__(self, config: ModelInstanceConfig):
        super().__init__(config)
        self.prediction_type = None  # 'continuous', 'categorical'
    
    def train(self, data: pd.DataFrame, start_date: datetime,
              end_date: datetime, **kwargs) -> None:
        """Train auxiliary model."""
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
        Make auxiliary predictions.
        
        Returns:
            DataFrame indexed by ticker with prediction columns
            (e.g., 'volatility', 'regime', etc.)
        """
        if allow_retrain and self._check_retrain_needed(date):
            train_end = date - timedelta(days=1)
            train_start = train_end - timedelta(days=self.training_history)
            
            self.train(data, train_start, train_end)
        
        if not self.is_trained:
            raise ValueError(f"Model {self.name} not trained")
        
        self._validate_data(data, self.lookback_history)
        
        return self._predict_implementation(data, date)


class MetaModel(ModelBase):
    """Abstract class for meta models."""
    
    def __init__(self, config: ModelInstanceConfig):
        super().__init__(config)
        self.required_predictions = config.auxiliary_dependencies or []  # List of model names needed
    
    def train(self, data: pd.DataFrame, start_date: datetime,
              end_date: datetime, predictions: Dict[str, pd.DataFrame],
              **kwargs) -> None:
        """
        Train meta model on historical predictions.
        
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
        Make meta predictions based on current model predictions.
        
        Args:
            data: Market data
            date: Prediction date
            current_predictions: Current predictions from dependency models
            allow_retrain: Whether to allow retraining
        """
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
    def _predict_implementation(self, data: pd.DataFrame, date: datetime,
                               current_predictions: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Meta model prediction implementation."""
        pass
