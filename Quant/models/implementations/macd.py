"""
MACD Trend Following Model - Updated to use pre-computed features
==================================================================

Uses MACD features already calculated by FeatureEngine.
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple
from datetime import datetime, timedelta
import logging

from Quant.models.base import BaseModel
from Quant.config.types import ModelInstanceConfig
from Quant.models.factory import ModelFactory
from Quant.data.lazy_data import LazyDataFrame


class MACDModel(BaseModel):
    """
    MACD-based trend following model using pre-computed features.
    
    Expects data with pre-computed features:
    - MACD (main line)
    - MACD_signal (signal line)
    - MACD_hist (histogram)
    
    Note: Feature names follow FeatureEngine conventions.
    """
    
    def __init__(self, config: ModelInstanceConfig):
        super().__init__(config)
        
        # Set model category
        self.model_category = 'trend_following'
        
        # Extract MACD parameters (for feature naming and documentation)
        self.fast_period = config.parameters.get('fast_period', 12)
        self.slow_period = config.parameters.get('slow_period', 26)
        self.signal_period = config.parameters.get('signal_period', 9)
        
        # Threshold for generating signals
        self.threshold = config.parameters.get('threshold', 0.0)
        self.use_percentage_threshold = config.parameters.get('use_percentage_threshold', True)
        
        # Confirmation settings
        self.require_histogram_confirmation = config.parameters.get(
            'require_histogram_confirmation', True
        )
        self.min_histogram_bars = config.parameters.get('min_histogram_bars', 2)
        
        # Advanced features
        self.use_divergence = config.parameters.get('use_divergence', False)
        self.use_adaptive_threshold = config.parameters.get('use_adaptive_threshold', True)
        
        # Learned parameters (set during training)
        self.historical_volatility = {}
        self.adaptive_threshold = {}
        self.price_macd_correlation = {}
        self.optimal_histogram_threshold = {}
        
        self.logger = logging.getLogger(f"{__name__}.{self.name}")
    
    def get_required_features(self) -> list:
        """Return list of features this model needs."""
        return [
            'close',
            'volume',
            'MACD',
            'MACD_signal',
            'MACD_hist'
        ]
    
    def _train_implementation(self, data: LazyDataFrame,
                            start_date: datetime, end_date: datetime) -> None:
        """
        Train MACD model.
        
        Data should already contain MACD features calculated by FeatureEngine.
        """
        # Filter to training window
        train_data = data.loc[
            (data.index.get_level_values(0) >= start_date) &
            (data.index.get_level_values(0) <= end_date)
        ]
        
        # Validate required features are present
        required_features = self.get_required_features()
        missing_features = [f for f in required_features if f not in train_data.columns]
        if missing_features:
            raise ValueError(f"Missing required features: {missing_features}")
        
        self.logger.info(
            f"Training MACD model with fast={self.fast_period}, "
            f"slow={self.slow_period}, signal={self.signal_period}"
        )
        
        # Learn parameters per ticker
        for ticker, group in train_data.groupby(level='ticker'):
            # 1. Historical volatility
            returns = group['close'].pct_change()
            self.historical_volatility[ticker] = returns.std()
            
            # 2. Adaptive threshold
            if self.use_adaptive_threshold:
                histogram = group['MACD_hist'].dropna()
                
                if len(histogram) > 0:
                    # Use volatility to adjust threshold
                    vol_multiplier = 1 + (self.historical_volatility[ticker] * 50)
                    
                    # Base threshold on histogram standard deviation
                    hist_std = histogram.std()
                    self.adaptive_threshold[ticker] = hist_std * 0.5 * vol_multiplier
                    
                    # Store histogram statistics for confidence scoring
                    self.optimal_histogram_threshold[ticker] = {
                        'std': hist_std,
                        'mean': histogram.mean(),
                        'p25': histogram.quantile(0.25),
                        'p75': histogram.quantile(0.75)
                    }
            else:
                self.adaptive_threshold[ticker] = self.threshold
            
            # 3. Price-MACD correlation (for divergence detection)
            if self.use_divergence:
                # Calculate correlation between price changes and MACD changes
                aligned = pd.concat([
                    group['close'].pct_change(),
                    group['MACD'].pct_change()
                ], axis=1)
                
                aligned.columns = ['price_change', 'macd_change']
                aligned = aligned.dropna()
                
                if len(aligned) > 10:
                    correlation = aligned.corr().loc['price_change', 'macd_change']
                    self.price_macd_correlation[ticker] = correlation
        
        self.logger.info(
            f"Training complete. Learned parameters for {len(self.historical_volatility)} tickers"
        )
        
        # Log some statistics
        if self.adaptive_threshold:
            avg_threshold = np.mean(list(self.adaptive_threshold.values()))
            self.logger.info(f"Average adaptive threshold: {avg_threshold:.6f}")
    
    def _predict_implementation(self, data: LazyDataFrame,
                               date: datetime) -> pd.DataFrame:
        """
        Generate MACD-based trading signals using pre-computed features.
        """
        # Validate date
        if date not in data.index.get_level_values(0):
            self.logger.warning(f"Date {date} not in data")
            return pd.DataFrame(columns=['signal', 'confidence'])
        
        # Get recent data for MACD history (need recent values for confirmation)
        lookback_date = date - timedelta(days=max(self.min_histogram_bars + 5, 10))
        recent_data = data.loc[
            (data.index.get_level_values(0) >= lookback_date) &
            (data.index.get_level_values(0) < date)
        ]
        
        # Validate required features are present
        required_features = self.get_required_features()
        missing_features = [f for f in required_features if f not in data.columns]
        if missing_features:
            self.logger.error(f"Missing required features: {missing_features}")
            return pd.DataFrame(columns=['signal', 'confidence'])
        
        # Get tickers for prediction date
        tickers = data.loc[date].index.tolist()
        
        # Generate signals for each ticker
        signals = []
        confidences = []
        
        for ticker in tickers:
            try:
                signal, confidence = self._generate_signal_for_ticker(
                    ticker, recent_data, data
                )
            except Exception as e:
                self.logger.warning(f"Error generating signal for {ticker}: {e}")
                signal, confidence = 0, 0.0
            
            signals.append(signal)
            confidences.append(confidence)
        
        # Create result DataFrame
        result = pd.DataFrame({
            'signal': signals,
            'confidence': confidences
        }, index=tickers)
        
        # Log signal distribution
        signal_counts = result['signal'].value_counts()
        self.logger.debug(
            f"Generated signals - Buy: {signal_counts.get(1, 0)}, "
            f"Sell: {signal_counts.get(-1, 0)}, Hold: {signal_counts.get(0, 0)}"
        )
        
        return result
    
    def _generate_signal_for_ticker(self, ticker: str,
                                    recent_data: pd.DataFrame,
                                    full_data: pd.DataFrame) -> Tuple[int, float]:
        """
        Generate signal and confidence for a single ticker.
        """
        # Get MACD data for this ticker
        ticker_macd = recent_data.loc[
            recent_data.index.get_level_values('ticker') == ticker
        ]
        
        if len(ticker_macd) < self.min_histogram_bars + 1:
            return 0, 0.0
        
        # Get recent MACD values (need at least 2 for crossover detection)
        recent_macd = ticker_macd.tail(max(self.min_histogram_bars + 1, 5))
        
        # Current and previous values
        curr_macd = recent_macd.iloc[-1]['MACD']
        curr_signal = recent_macd.iloc[-1]['MACD_signal']
        curr_histogram = recent_macd.iloc[-1]['MACD_hist']
        
        prev_macd = recent_macd.iloc[-2]['MACD']
        prev_signal = recent_macd.iloc[-2]['MACD_signal']
        prev_histogram = recent_macd.iloc[-2]['MACD_hist']
        
        # Check for NaN values
        if pd.isna([curr_macd, curr_signal, curr_histogram, prev_macd, prev_signal, prev_histogram]).any():
            return 0, 0.0
        
        # Get threshold (adaptive or fixed)
        threshold = self.adaptive_threshold.get(ticker, self.threshold)
        
        # Convert to percentage if needed
        if self.use_percentage_threshold:
            current_price = recent_macd.iloc[-1]['close']
            if current_price > 0:
                threshold = threshold * current_price / 100
        
        # Detect crossover
        signal = 0
        base_confidence = 0.0
        
        # Bullish crossover: MACD crosses above signal line
        if prev_macd <= prev_signal and curr_macd > curr_signal + threshold:
            signal = 1
            # Confidence based on strength of crossover
            if abs(curr_signal) > 1e-8:
                crossover_strength = (curr_macd - curr_signal) / abs(curr_signal)
                base_confidence = min(abs(crossover_strength) * 2, 1.0)
            else:
                base_confidence = 0.5
        
        # Bearish crossover: MACD crosses below signal line
        elif prev_macd >= prev_signal and curr_macd < curr_signal - threshold:
            signal = -1
            if abs(curr_signal) > 1e-8:
                crossover_strength = (curr_signal - curr_macd) / abs(curr_signal)
                base_confidence = min(abs(crossover_strength) * 2, 1.0)
            else:
                base_confidence = 0.5
        
        # No crossover - check for continuation signals
        elif abs(curr_histogram) > threshold:
            if curr_histogram > 0:
                signal = 1
                # Lower confidence for continuation
                base_confidence = min(abs(curr_histogram) / (threshold * 5), 0.6)
            else:
                signal = -1
                base_confidence = min(abs(curr_histogram) / (threshold * 5), 0.6)
        
        # Histogram confirmation
        if signal != 0 and self.require_histogram_confirmation:
            # Check if histogram has been consistently in same direction
            recent_histograms = recent_macd['MACD_hist'].tail(self.min_histogram_bars)
            
            if signal == 1:
                # For buy signal, histogram should be positive and increasing
                if not all(recent_histograms > 0):
                    signal = 0
                    base_confidence = 0.0
                elif recent_histograms.is_monotonic_increasing:
                    # Boost confidence if histogram is strengthening
                    base_confidence = min(base_confidence * 1.3, 1.0)
            
            elif signal == -1:
                # For sell signal, histogram should be negative and decreasing
                if not all(recent_histograms < 0):
                    signal = 0
                    base_confidence = 0.0
                elif recent_histograms.is_monotonic_decreasing:
                    base_confidence = min(base_confidence * 1.3, 1.0)
        
        # Divergence check (if enabled)
        if signal != 0 and self.use_divergence and ticker in self.price_macd_correlation:
            divergence_present = self._check_divergence(ticker, ticker_macd, full_data)
            
            if divergence_present:
                # Divergence strengthens signal
                base_confidence = min(base_confidence * 1.2, 1.0)
        
        # Adjust confidence based on volatility
        if ticker in self.historical_volatility:
            vol = self.historical_volatility[ticker]
            # Higher volatility = lower confidence
            vol_adjustment = 1 / (1 + vol * 10)
            base_confidence *= vol_adjustment
        
        # Normalize confidence based on histogram statistics
        if ticker in self.optimal_histogram_threshold:
            hist_stats = self.optimal_histogram_threshold[ticker]
            hist_std = hist_stats['std']
            
            if hist_std > 0:
                # Normalize by how many standard deviations away we are
                normalized_strength = abs(curr_histogram) / hist_std
                # Scale confidence by normalized strength (cap at 1.0)
                base_confidence = min(normalized_strength * 0.4, 1.0)
        
        # Final confidence clamping
        confidence = np.clip(base_confidence, 0.0, 1.0)
        
        return signal, confidence
    
    def _check_divergence(self, ticker: str, macd_data: pd.DataFrame,
                         full_data: pd.DataFrame) -> bool:
        """
        Check for bullish or bearish divergence.
        """
        try:
            # Get recent data (last 20 bars)
            ticker_macd = macd_data.tail(20)
            
            if len(ticker_macd) < 10:
                return False
            
            prices = ticker_macd['close']
            macd_values = ticker_macd['MACD']
            
            # Simple divergence detection:
            # - Bullish divergence: price making lower lows, MACD making higher lows
            # - Bearish divergence: price making higher highs, MACD making lower highs
            
            # Find recent swing points (simplified)
            price_trend = prices.iloc[-1] - prices.iloc[0]
            macd_trend = macd_values.iloc[-1] - macd_values.iloc[0]
            
            # Divergence if trends are opposite
            divergence = (price_trend * macd_trend) < 0
            
            return divergence
            
        except Exception as e:
            self.logger.debug(f"Divergence check failed for {ticker}: {e}")
            return False
    
    def get_hyperparameter_space(self) -> Dict:
        """Define hyperparameter search space for optimization."""
        return {
            'fast_period': {
                'type': 'categorical',
                'values': [8, 10, 12, 15],
                'default': 12,
                'description': 'Fast EMA period',
                'affects_features': True,
                'group': 'macd_core'
            },
            'slow_period': {
                'type': 'categorical',
                'values': [20, 24, 26, 30],
                'default': 26,
                'description': 'Slow EMA period',
                'affects_features': True,
                'group': 'macd_core'
            },
            'signal_period': {
                'type': 'int',
                'range': [7, 12],
                'default': 9,
                'description': 'Signal line EMA period',
                'affects_features': True,
                'group': 'macd_core'
            },
            'threshold': {
                'type': 'float',
                'range': [0.0, 0.05],
                'step': 0.005,
                'default': 0.0,
                'description': 'Crossover threshold (absolute or percentage)',
                'group': 'signal_generation'
            },
            'use_percentage_threshold': {
                'type': 'categorical',
                'values': [True, False],
                'default': True,
                'description': 'Use percentage-based threshold',
                'group': 'signal_generation'
            },
            'require_histogram_confirmation': {
                'type': 'categorical',
                'values': [True, False],
                'default': True,
                'description': 'Require histogram confirmation for signals',
                'group': 'confirmation'
            },
            'min_histogram_bars': {
                'type': 'int',
                'range': [1, 5],
                'default': 2,
                'description': 'Minimum bars for histogram confirmation',
                'group': 'confirmation'
            },
            'use_divergence': {
                'type': 'categorical',
                'values': [True, False],
                'default': False,
                'description': 'Use divergence detection',
                'group': 'advanced'
            },
            'use_adaptive_threshold': {
                'type': 'categorical',
                'values': [True, False],
                'default': True,
                'description': 'Use volatility-adaptive thresholds',
                'group': 'advanced'
            }
        }
    
    def _get_model_state(self) -> Dict:
        """Get complete model state for serialization."""
        return {
            'fast_period': self.fast_period,
            'slow_period': self.slow_period,
            'signal_period': self.signal_period,
            'threshold': self.threshold,
            'use_percentage_threshold': self.use_percentage_threshold,
            'require_histogram_confirmation': self.require_histogram_confirmation,
            'min_histogram_bars': self.min_histogram_bars,
            'use_divergence': self.use_divergence,
            'use_adaptive_threshold': self.use_adaptive_threshold,
            'historical_volatility': self.historical_volatility,
            'adaptive_threshold': self.adaptive_threshold,
            'price_macd_correlation': self.price_macd_correlation,
            'optimal_histogram_threshold': self.optimal_histogram_threshold
        }
    
    def _set_model_state(self, state: Dict) -> None:
        """Restore model state from serialization."""
        self.fast_period = state.get('fast_period', 12)
        self.slow_period = state.get('slow_period', 26)
        self.signal_period = state.get('signal_period', 9)
        self.threshold = state.get('threshold', 0.0)
        self.use_percentage_threshold = state.get('use_percentage_threshold', True)
        self.require_histogram_confirmation = state.get('require_histogram_confirmation', True)
        self.min_histogram_bars = state.get('min_histogram_bars', 2)
        self.use_divergence = state.get('use_divergence', False)
        self.use_adaptive_threshold = state.get('use_adaptive_threshold', True)
        self.historical_volatility = state.get('historical_volatility', {})
        self.adaptive_threshold = state.get('adaptive_threshold', {})
        self.price_macd_correlation = state.get('price_macd_correlation', {})
        self.optimal_histogram_threshold = state.get('optimal_histogram_threshold', {})


# Register the model with the factory
ModelFactory.register('MACDModel', MACDModel)
ModelFactory.register('MACD', MACDModel)
