

"""
Moving Average Crossover Model Implementation.
"""

import numpy as np
import pandas as pd
from typing import Dict
from datetime import datetime, timedelta

from Quant.models.base import BaseModel
from Quant.config.types import ModelInstanceConfig
from Quant.models.factory import ModelFactory


class MovingAverageCrossoverModel(BaseModel):
    """
    Moving Average Crossover Strategy.
    
    Generates buy signal when fast MA crosses above slow MA,
    sell signal when fast MA crosses below slow MA.
    """
    
    def __init__(self, config: ModelInstanceConfig):
        super().__init__(config)
        
        self.model_category = 'trend_following'
        
        # Parameters
        self.fast_period = config.parameters.get('fast_period', 20)
        self.slow_period = config.parameters.get('slow_period', 50)
        self.ma_type = config.parameters.get('ma_type', 'SMA')  # SMA or EMA
        self.threshold = config.parameters.get('threshold', 0.02)  # 2% threshold
        
        # Learned parameters
        self.historical_volatility = {}
        self.optimal_thresholds = {}
    
    def _train_implementation(self, data: pd.DataFrame,
                            start_date: datetime, end_date: datetime) -> None:
        """
        Train MA crossover model.
        
        Learns optimal thresholds based on volatility.
        """
        train_data = data.loc[
            (data.index.get_level_values(0) >= start_date) &
            (data.index.get_level_values(0) <= end_date)
        ]
        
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
    
    def _predict_implementation(self, data: pd.DataFrame,
                               date: datetime) -> pd.DataFrame:
        """
        Generate MA crossover signals.
        """
        # Get recent data for MA calculation
        lookback_date = date - timedelta(days=max(self.slow_period * 2, self.lookback_history))
        recent_data = data.loc[
            (data.index.get_level_values(0) >= lookback_date) &
            (data.index.get_level_values(0) < date)
        ]
        
        # Get tickers for prediction date
        if date not in data.index.get_level_values(0):
            return pd.DataFrame(columns=['signal', 'confidence'])
        
        tickers = data.loc[date].index.tolist()
        
        # Calculate moving averages
        ma_data = self._calculate_moving_averages(recent_data)
        
        # Generate signals
        signals = []
        confidences = []
        
        for ticker in tickers:
            if ticker not in ma_data.index.get_level_values('ticker'):
                signals.append(0)
                confidences.append(0.0)
                continue
            
            ticker_ma = ma_data.loc[
                ma_data.index.get_level_values('ticker') == ticker
            ]
            
            if len(ticker_ma) < 2:
                signals.append(0)
                confidences.append(0.0)
                continue
            
            # Get last two values
            last_two = ticker_ma.tail(2)
            
            fast_prev = last_two.iloc[0]['fast_ma']
            slow_prev = last_two.iloc[0]['slow_ma']
            fast_curr = last_two.iloc[1]['fast_ma']
            slow_curr = last_two.iloc[1]['slow_ma']
            
            # Get threshold
            threshold = self.optimal_thresholds.get(ticker, self.threshold)
            
            # Calculate crossover
            prev_diff = (fast_prev - slow_prev) / slow_prev
            curr_diff = (fast_curr - slow_curr) / slow_curr
            
            signal = 0
            confidence = 0.0
            
            # Bullish crossover
            if prev_diff < 0 and curr_diff > threshold:
                signal = 1
                confidence = min(abs(curr_diff) / (threshold * 3), 1.0)
            
            # Bearish crossover
            elif prev_diff > 0 and curr_diff < -threshold:
                signal = -1
                confidence = min(abs(curr_diff) / (threshold * 3), 1.0)
            
            # Continue existing trend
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
    
    def _calculate_moving_averages(self, data: pd.DataFrame) -> pd.DataFrame:
        """Calculate moving averages for all tickers."""
        result_list = []
        
        for ticker, group in data.groupby(level='ticker'):
            group = group.sort_index(level='date')
            prices = group['close']
            
            if self.ma_type == 'SMA':
                fast_ma = prices.rolling(window=self.fast_period).mean()
                slow_ma = prices.rolling(window=self.slow_period).mean()
            else:  # EMA
                fast_ma = prices.ewm(span=self.fast_period, adjust=False).mean()
                slow_ma = prices.ewm(span=self.slow_period, adjust=False).mean()
            
            ticker_result = pd.DataFrame({
                'fast_ma': fast_ma,
                'slow_ma': slow_ma
            })
            
            result_list.append(ticker_result)
        
        return pd.concat(result_list)
    
    def get_hyperparameter_space(self) -> Dict:
        """Define hyperparameter search space."""
        return {
            'fast_period': {
                'type': 'categorical',
                'values': [10, 20, 30, 40],
                'default': 20,
                'description': 'Fast moving average period'
            },
            'slow_period': {
                'type': 'categorical',
                'values': [50, 100, 150, 200],
                'default': 50,
                'description': 'Slow moving average period'
            },
            'ma_type': {
                'type': 'categorical',
                'values': ['SMA', 'EMA'],
                'default': 'SMA',
                'description': 'Type of moving average'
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


# Register the model
ModelFactory.register('MovingAverageCrossover', MovingAverageCrossoverModel)
