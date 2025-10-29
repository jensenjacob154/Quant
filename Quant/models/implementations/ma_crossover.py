"""
Moving Average Crossover Model - Updated to use pre-computed features
======================================================================

Uses features already calculated by FeatureEngine instead of recalculating.
"""

import numpy as np
import pandas as pd
from typing import Dict
from datetime import datetime, timedelta

from Quant.models.base import BaseModel
from Quant.config.types import ModelInstanceConfig
from Quant.models.factory import ModelFactory
from Quant.data.lazy_data import LazyDataFrame


class MovingAverageCrossoverModel(BaseModel):
    """
    Moving Average Crossover Strategy using pre-computed features.
    
    Generates buy signal when fast MA crosses above slow MA,
    sell signal when fast MA crosses below slow MA.
    
    Expects data with pre-computed features:
    - SMA_{fast_period} or EMA_{fast_period}
    - SMA_{slow_period} or EMA_{slow_period}
    """
    
    def __init__(self, config: ModelInstanceConfig):
        super().__init__(config)
        
        self.model_category = 'trend_following'
        
        # Parameters
        self.fast_period = config.parameters.get('fast_period', 20)
        self.slow_period = config.parameters.get('slow_period', 50)
        self.ma_type = config.parameters.get('ma_type', 'SMA')  # SMA or EMA
        self.threshold = config.parameters.get('threshold', 0.02)  # 2% threshold
        
        # Construct feature names
        self.fast_ma_feature = f"{self.ma_type}_{self.fast_period}"
        self.slow_ma_feature = f"{self.ma_type}_{self.slow_period}"
        
        # Learned parameters
        self.historical_volatility = {}
        self.optimal_thresholds = {}
    
    def get_required_features(self) -> list:
        """Return list of features this model needs."""
        return [
            'close',
            'volume',
            self.fast_ma_feature,
            self.slow_ma_feature
        ]
    
    def _train_implementation(self, data: LazyDataFrame,
                            start_date: datetime, end_date: datetime) -> None:
        """
        Train MA crossover model.
        
        Learns optimal thresholds based on volatility.
        Data should already contain the required MA features.
        """
        
        train_data = data.loc[
            (data.index.get_level_values(0) >= start_date) &
            (data.index.get_level_values(0) <= end_date)
        ]
        
        # Validate required features are present
        required_features = self.get_required_features()
        missing_features = [f for f in required_features if f not in train_data.columns]
        if missing_features:
            raise ValueError(f"Missing required features: {missing_features}")
        
        # Calculate historical volatility per ticker
        for ticker, group in train_data.groupby(level='ticker'):
            returns = group['close'].pct_change()
            volatility = returns.std()
            
            self.historical_volatility[ticker] = volatility
            
            # Adjust threshold based on volatility
            # Higher volatility = need bigger crossover to confirm signal
            self.optimal_thresholds[ticker] = self.threshold * (1 + volatility * 10)
        
        self.logger.info(
            f"Trained MA model: fast={self.fast_period}, slow={self.slow_period}, "
            f"type={self.ma_type}"
        )
    
    def _predict_implementation(self, data: LazyDataFrame,
                               date: datetime) -> pd.DataFrame:
        """
        Generate MA crossover signals using pre-computed features.
        """
        # Get recent data for lookback (need at least 2 points to detect crossover)
        lookback_date = date - timedelta(days=10)  # Need recent history for crossover
        recent_data = data.loc[
            (data.index.get_level_values(0) >= lookback_date) &
            (data.index.get_level_values(0) < date)
        ]
        
        # Get tickers for prediction date
        if date not in data.index.get_level_values(0):
            return pd.DataFrame(columns=['signal', 'confidence'])
        
        tickers = data.loc[date].index.tolist()
        
        # Validate required features are present
        required_features = self.get_required_features()
        missing_features = [f for f in required_features if f not in data.columns]
        if missing_features:
            self.logger.error(f"Missing required features: {missing_features}")
            return pd.DataFrame(columns=['signal', 'confidence'])
        
        # Generate signals
        signals = []
        confidences = []
        
        for ticker in tickers:
            if ticker not in recent_data.index.get_level_values('ticker'):
                signals.append(0)
                confidences.append(0.0)
                continue
            
            ticker_data = recent_data.loc[
                recent_data.index.get_level_values('ticker') == ticker
            ]
            
            if len(ticker_data) < 2:
                signals.append(0)
                confidences.append(0.0)
                continue
            
            # Get last two values for crossover detection
            last_two = ticker_data.tail(2)
            
            fast_prev = last_two.iloc[0][self.fast_ma_feature]
            slow_prev = last_two.iloc[0][self.slow_ma_feature]
            fast_curr = last_two.iloc[1][self.fast_ma_feature]
            slow_curr = last_two.iloc[1][self.slow_ma_feature]
            
            # Check for NaN values
            if pd.isna([fast_prev, slow_prev, fast_curr, slow_curr]).any():
                signals.append(0)
                confidences.append(0.0)
                continue
            
            # Get threshold
            threshold = self.optimal_thresholds.get(ticker, self.threshold)
            
            # Calculate crossover percentage
            if slow_prev == 0 or slow_curr == 0:
                signals.append(0)
                confidences.append(0.0)
                continue
            
            prev_diff = (fast_prev - slow_prev) / slow_prev
            curr_diff = (fast_curr - slow_curr) / slow_curr
            
            signal = 0
            confidence = 0.0
            
            # Bullish crossover: fast MA crosses above slow MA
            if prev_diff < 0 and curr_diff > threshold:
                signal = 1
                confidence = min(abs(curr_diff) / (threshold * 3), 1.0)
            
            # Bearish crossover: fast MA crosses below slow MA
            elif prev_diff > 0 and curr_diff < -threshold:
                signal = -1
                confidence = min(abs(curr_diff) / (threshold * 3), 1.0)
            
            # Continue existing trend (without crossover)
            elif curr_diff > threshold:
                signal = 1
                confidence = min(abs(curr_diff) / (threshold * 5), 0.5)
            
            elif curr_diff < -threshold:
                signal = -1
                confidence = min(abs(curr_diff) / (threshold * 5), 0.5)
            
            signals.append(signal)
            confidences.append(confidence)
        
        result = pd.DataFrame({
            'signal': signals,
            'confidence': confidences
        }, index=tickers)
        
        return result
    
    def get_hyperparameter_space(self) -> Dict:
        """Define hyperparameter search space."""
        return {
            'fast_period': {
                'type': 'categorical',
                'values': [10, 20, 30, 40],
                'default': 20,
                'description': 'Fast moving average period',
                'affects_features': True,
                'feature_template': ['{ma_type}_{value}']
            },
            'slow_period': {
                'type': 'categorical',
                'values': [50, 100, 150, 200],
                'default': 50,
                'description': 'Slow moving average period',
                'affects_features': True,
                'feature_template': ['{ma_type}_{value}']
            },
            'ma_type': {
                'type': 'categorical',
                'values': ['SMA', 'EMA'],
                'default': 'SMA',
                'description': 'Type of moving average',
                'affects_features': True
            },
            'threshold': {
                'type': 'float',
                'range': [0.01, 0.05],
                'step': 0.005,
                'default': 0.02,
                'description': 'Crossover threshold percentage'
            }
        }
    
    def _get_model_state(self) -> Dict:
        """Get model state."""
        return {
            'fast_period': self.fast_period,
            'slow_period': self.slow_period,
            'ma_type': self.ma_type,
            'threshold': self.threshold,
            'historical_volatility': self.historical_volatility,
            'optimal_thresholds': self.optimal_thresholds
        }
    
    def _set_model_state(self, state: Dict) -> None:
        """Set model state."""
        self.fast_period = state.get('fast_period', 20)
        self.slow_period = state.get('slow_period', 50)
        self.ma_type = state.get('ma_type', 'SMA')
        self.threshold = state.get('threshold', 0.02)
        self.historical_volatility = state.get('historical_volatility', {})
        self.optimal_thresholds = state.get('optimal_thresholds', {})
        
        # Update feature names
        self.fast_ma_feature = f"{self.ma_type}_{self.fast_period}"
        self.slow_ma_feature = f"{self.ma_type}_{self.slow_period}"


# Register the model
ModelFactory.register('MovingAverageCrossover', MovingAverageCrossoverModel)
