"""
Breakout Trend Following Model - Updated to use pre-computed features
======================================================================

Uses features already calculated by FeatureEngine including Bollinger Bands,
ATR, and moving averages for breakout detection.
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional, List
from datetime import datetime, timedelta
import logging

from Quant.models.base import BaseModel
from Quant.config.types import ModelInstanceConfig
from Quant.models.factory import ModelFactory
from Quant.data.lazy_data import LazyDataFrame


class BreakoutModel(BaseModel):
    """
    Price breakout detection model using pre-computed features.
    
    Expects data with pre-computed features depending on breakout method:
    - Donchian: High_{N}, Low_{N} (rolling high/low)
    - Bollinger: BB_upper_{N}, BB_lower_{N}, BB_middle_{N}
    - ATR: ATR_{N} (for dynamic thresholds)
    - Volume: Volume_SMA_{N}, Volume_Ratio_{N}
    """
    
    def __init__(self, config: ModelInstanceConfig):
        super().__init__(config)
        
        # Set model category
        self.model_category = 'trend_following'
        
        # Breakout detection parameters
        self.lookback_period = config.parameters.get('lookback_period', 20)
        self.breakout_method = config.parameters.get('breakout_method', 'donchian')
        
        # Confirmation parameters
        self.require_volume_confirmation = config.parameters.get(
            'require_volume_confirmation', True
        )
        self.volume_threshold = config.parameters.get('volume_threshold', 1.5)
        
        self.require_volatility_expansion = config.parameters.get(
            'require_volatility_expansion', False
        )
        
        # Breakout validation
        self.min_consolidation_period = config.parameters.get('min_consolidation_period', 5)
        self.max_consolidation_range = config.parameters.get('max_consolidation_range', 0.05)
        
        # Risk management
        self.breakout_threshold = config.parameters.get('breakout_threshold', 0.01)
        self.use_atr_threshold = config.parameters.get('use_atr_threshold', True)
        self.atr_multiplier = config.parameters.get('atr_multiplier', 1.5)
        
        # Bollinger-specific (if using bollinger method)
        self.bb_period = config.parameters.get('bb_period', 20)
        self.bb_std = config.parameters.get('bb_std', 2.0)
        
        # Construct feature names
        self._update_feature_names()
        
        # Learned parameters (set during training)
        self.average_true_range = {}
        self.typical_consolidation_range = {}
        self.average_volume = {}
        self.breakout_success_rate = {}
        self.optimal_thresholds = {}
        
        self.logger = logging.getLogger(f"{__name__}.{self.name}")
    
    def _update_feature_names(self):
        """Update feature names based on parameters."""
        self.high_feature = f"High_{self.lookback_period}"
        self.low_feature = f"Low_{self.lookback_period}"
        self.bb_upper_feature = f"BB_upper_{self.bb_period}"
        self.bb_lower_feature = f"BB_lower_{self.bb_period}"
        self.bb_middle_feature = f"BB_middle_{self.bb_period}"
        self.atr_feature = f"ATR_14"  # Standard ATR period
        self.volume_sma_feature = f"Volume_SMA_{self.lookback_period}"
        self.volume_ratio_feature = f"Volume_Ratio_{self.lookback_period}"
        self.volatility_feature = f"Volatility_{self.lookback_period}"
    
    def get_required_features(self) -> list:
        """Return list of features this model needs based on breakout method."""
        base_features = ['open', 'high', 'low', 'close', 'volume']
        
        if self.breakout_method == 'donchian':
            base_features.extend([
                self.high_feature,
                self.low_feature
            ])
        elif self.breakout_method == 'bollinger':
            base_features.extend([
                self.bb_upper_feature,
                self.bb_lower_feature,
                self.bb_middle_feature
            ])
        elif self.breakout_method == 'range':
            base_features.extend([
                self.high_feature,
                self.low_feature
            ])
        
        # Add ATR if using dynamic thresholds
        if self.use_atr_threshold:
            base_features.append(self.atr_feature)
        
        # Add volume features if confirming with volume
        if self.require_volume_confirmation:
            base_features.extend([
                self.volume_sma_feature,
                self.volume_ratio_feature
            ])
        
        # Add volatility if checking expansion
        if self.require_volatility_expansion:
            base_features.append(self.volatility_feature)
        
        return base_features
    
    def _train_implementation(self, data: pd.DataFrame,
                            start_date: datetime, end_date: datetime) -> None:
        """
        Train breakout model using pre-computed features.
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
            f"Training Breakout model with method={self.breakout_method}, "
            f"lookback={self.lookback_period}"
        )
        
        # Learn parameters per ticker
        for ticker, group in train_data.groupby(level='ticker'):
            group = group.sort_index(level='date')
            
            # 1. Calculate ATR if using it (or use pre-computed)
            if self.use_atr_threshold and self.atr_feature in group.columns:
                self.average_true_range[ticker] = group[self.atr_feature].mean()
            else:
                # Fallback: calculate from high-low range
                self.average_true_range[ticker] = (group['high'] - group['low']).mean()
            
            # 2. Analyze consolidation patterns
            consolidation_ranges = self._detect_consolidation_periods(group)
            if len(consolidation_ranges) > 0:
                self.typical_consolidation_range[ticker] = np.median(consolidation_ranges)
            else:
                self.typical_consolidation_range[ticker] = 0.03  # Default 3%
            
            # 3. Average volume
            if self.volume_sma_feature in group.columns:
                self.average_volume[ticker] = group[self.volume_sma_feature].mean()
            else:
                self.average_volume[ticker] = group['volume'].mean()
            
            # 4. Breakout success rate
            breakout_signals, outcomes = self._analyze_historical_breakouts(group)
            if len(outcomes) > 0:
                self.breakout_success_rate[ticker] = np.mean(outcomes)
            else:
                self.breakout_success_rate[ticker] = 0.5  # Neutral
            
            # 5. Optimal threshold
            if self.use_atr_threshold:
                self.optimal_thresholds[ticker] = self.average_true_range[ticker] * self.atr_multiplier
            else:
                # Use percentage-based threshold
                avg_price = group['close'].mean()
                self.optimal_thresholds[ticker] = avg_price * self.breakout_threshold
        
        self.logger.info(
            f"Training complete. Learned parameters for {len(self.average_true_range)} tickers"
        )
        
        # Log statistics
        avg_success_rate = np.mean(list(self.breakout_success_rate.values()))
        self.logger.info(f"Average historical breakout success rate: {avg_success_rate:.2%}")
    
    def _predict_implementation(self, data: pd.DataFrame,
                               date: datetime) -> pd.DataFrame:
        """
        Generate breakout trading signals using pre-computed features.
        """
        # Validate date
        if date not in data.index.get_level_values(0):
            self.logger.warning(f"Date {date} not in data")
            return pd.DataFrame(columns=['signal', 'confidence'])
        
        # Get recent data (need some history for confirmation checks)
        lookback_date = date - timedelta(days=max(self.min_consolidation_period + 5, 10))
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
        
        # Get current data
        current_data = data.loc[date]
        
        # Generate signals for each ticker
        signals = []
        confidences = []
        
        for ticker in tickers:
            try:
                signal, confidence = self._generate_signal_for_ticker(
                    ticker, recent_data, current_data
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
                                    current_data: pd.DataFrame) -> Tuple[int, float]:
        """
        Generate signal and confidence for a single ticker using pre-computed features.
        """
        # Get ticker data
        ticker_data = recent_data.loc[
            recent_data.index.get_level_values('ticker') == ticker
        ]
        
        if len(ticker_data) < 2:
            return 0, 0.0
        
        ticker_data = ticker_data.sort_index(level='date')
        
        # Get current price and volume
        if ticker not in current_data.index:
            return 0, 0.0
        
        current_price = current_data.loc[ticker, 'close']
        current_volume = current_data.loc[ticker, 'volume']
        
        # Check for NaN
        if pd.isna(current_price) or pd.isna(current_volume):
            return 0, 0.0
        
        # Detect breakout based on method using pre-computed features
        if self.breakout_method == 'donchian':
            breakout_signal, breakout_strength = self._detect_donchian_breakout(
                ticker_data, current_price
            )
        elif self.breakout_method == 'bollinger':
            breakout_signal, breakout_strength = self._detect_bollinger_breakout(
                ticker_data, current_price
            )
        elif self.breakout_method == 'range':
            breakout_signal, breakout_strength = self._detect_range_breakout(
                ticker_data, current_price
            )
        else:
            self.logger.warning(f"Unknown breakout method: {self.breakout_method}")
            return 0, 0.0
        
        # No breakout detected
        if breakout_signal == 0:
            return 0, 0.0
        
        # Base confidence from breakout strength
        confidence = breakout_strength
        
        # Volume confirmation using pre-computed features
        if self.require_volume_confirmation:
            volume_confirmed = self._check_volume_confirmation(
                ticker, ticker_data, current_volume
            )
            
            if not volume_confirmed:
                # Reduce confidence or reject signal
                confidence *= 0.5
                if confidence < 0.3:
                    return 0, 0.0
            else:
                # Boost confidence with volume confirmation
                confidence = min(confidence * 1.2, 1.0)
        
        # Consolidation validation
        if self.min_consolidation_period > 0:
            is_consolidating = self._check_consolidation(ticker_data)
            
            if not is_consolidating:
                # Reduce confidence if no prior consolidation
                confidence *= 0.7
        
        # Volatility expansion check using pre-computed features
        if self.require_volatility_expansion:
            volatility_expanding = self._check_volatility_expansion(ticker_data)
            
            if not volatility_expanding:
                confidence *= 0.6
            else:
                confidence = min(confidence * 1.15, 1.0)
        
        # Adjust confidence based on historical success rate
        if ticker in self.breakout_success_rate:
            success_rate = self.breakout_success_rate[ticker]
            # Scale confidence by historical performance
            confidence *= (0.5 + success_rate)
        
        # Final confidence clamping
        confidence = np.clip(confidence, 0.0, 1.0)
        
        return breakout_signal, confidence
    
    def _detect_donchian_breakout(self, data: pd.DataFrame,
                                  current_price: float) -> Tuple[int, float]:
        """
        Detect Donchian Channel breakout using pre-computed High/Low features.
        """
        # Get the most recent values
        if len(data) == 0:
            return 0, 0.0
        
        recent = data.tail(1).iloc[0]
        
        # Use pre-computed High and Low features
        if self.high_feature not in recent.index or self.low_feature not in recent.index:
            return 0, 0.0
        
        donchian_high = recent[self.high_feature]
        donchian_low = recent[self.low_feature]
        
        # Check for NaN
        if pd.isna(donchian_high) or pd.isna(donchian_low):
            return 0, 0.0
        
        donchian_range = donchian_high - donchian_low
        
        if donchian_range == 0:
            return 0, 0.0
        
        # Get threshold
        threshold = self.optimal_thresholds.get(
            data.index.get_level_values('ticker')[0],
            donchian_range * 0.02  # 2% of range
        )
        
        # Check for breakout
        signal = 0
        strength = 0.0
        
        # Upward breakout
        if current_price > donchian_high + threshold:
            signal = 1
            # Strength based on how far above the high
            strength = min((current_price - donchian_high) / donchian_range, 1.0)
        
        # Downward breakout
        elif current_price < donchian_low - threshold:
            signal = -1
            strength = min((donchian_low - current_price) / donchian_range, 1.0)
        
        return signal, strength
    
    def _detect_bollinger_breakout(self, data: pd.DataFrame,
                                   current_price: float) -> Tuple[int, float]:
        """
        Detect Bollinger Band breakout using pre-computed BB features.
        """
        # Get the most recent BB values
        if len(data) == 0:
            return 0, 0.0
        
        recent = data.tail(1).iloc[0]
        
        # Use pre-computed Bollinger Band features
        if (self.bb_upper_feature not in recent.index or
            self.bb_lower_feature not in recent.index or
            self.bb_middle_feature not in recent.index):
            return 0, 0.0
        
        latest_upper = recent[self.bb_upper_feature]
        latest_lower = recent[self.bb_lower_feature]
        latest_middle = recent[self.bb_middle_feature]
        
        # Check for NaN
        if pd.isna([latest_upper, latest_lower, latest_middle]).any():
            return 0, 0.0
        
        band_width = latest_upper - latest_lower
        
        if band_width == 0:
            return 0, 0.0
        
        # Check for breakout
        signal = 0
        strength = 0.0
        
        # Upward breakout
        if current_price > latest_upper:
            signal = 1
            # Strength based on distance above upper band
            strength = min((current_price - latest_upper) / band_width, 1.0)
        
        # Downward breakout
        elif current_price < latest_lower:
            signal = -1
            strength = min((latest_lower - current_price) / band_width, 1.0)
        
        return signal, strength
    
    def _detect_range_breakout(self, data: pd.DataFrame,
                               current_price: float) -> Tuple[int, float]:
        """
        Detect consolidation range breakout using pre-computed High/Low.
        """
        # Use recent data to identify range
        recent_data = data.tail(self.lookback_period)
        
        if len(recent_data) < self.min_consolidation_period:
            return 0, 0.0
        
        # Use pre-computed High/Low or calculate from raw data
        if self.high_feature in recent_data.columns and self.low_feature in recent_data.columns:
            range_high = recent_data[self.high_feature].iloc[-1]
            range_low = recent_data[self.low_feature].iloc[-1]
        else:
            range_high = recent_data['high'].max()
            range_low = recent_data['low'].min()
        
        # Check for NaN
        if pd.isna(range_high) or pd.isna(range_low):
            return 0, 0.0
        
        range_middle = (range_high + range_low) / 2
        range_width = range_high - range_low
        
        if range_width == 0:
            return 0, 0.0
        
        # Check if recent prices have been consolidating
        recent_closes = recent_data['close'].tail(self.min_consolidation_period)
        close_range = recent_closes.max() - recent_closes.min()
        
        # Range should be relatively tight for consolidation
        if close_range / range_middle > self.max_consolidation_range:
            # Not consolidating, less reliable breakout
            consolidation_factor = 0.5
        else:
            consolidation_factor = 1.0
        
        # Get threshold
        ticker = data.index.get_level_values('ticker')[0]
        threshold = self.optimal_thresholds.get(ticker, range_width * 0.02)
        
        # Check for breakout
        signal = 0
        strength = 0.0
        
        # Upward breakout
        if current_price > range_high + threshold:
            signal = 1
            strength = min((current_price - range_high) / range_width, 1.0)
            strength *= consolidation_factor
        
        # Downward breakout
        elif current_price < range_low - threshold:
            signal = -1
            strength = min((range_low - current_price) / range_width, 1.0)
            strength *= consolidation_factor
        
        return signal, strength
    
    def _check_volume_confirmation(self, ticker: str, data: pd.DataFrame,
                                  current_volume: float) -> bool:
        """
        Check if breakout is confirmed by volume using pre-computed features.
        """
        # Try to use pre-computed volume ratio first
        if len(data) > 0 and self.volume_ratio_feature in data.columns:
            recent_ratio = data[self.volume_ratio_feature].tail(1).iloc[0]
            if not pd.isna(recent_ratio):
                return recent_ratio >= self.volume_threshold
        
        # Fallback: use average volume
        avg_volume = self.average_volume.get(ticker)
        
        if avg_volume is None or avg_volume == 0:
            # Calculate from recent data
            if self.volume_sma_feature in data.columns:
                avg_volume = data[self.volume_sma_feature].tail(1).iloc[0]
            else:
                avg_volume = data['volume'].mean()
        
        if avg_volume == 0:
            return True  # Can't validate, assume confirmed
        
        # Check if current volume exceeds threshold
        volume_ratio = current_volume / avg_volume
        
        return volume_ratio >= self.volume_threshold
    
    def _check_consolidation(self, data: pd.DataFrame) -> bool:
        """
        Check if price has been consolidating prior to breakout.
        """
        # Get recent data
        recent_data = data.tail(self.min_consolidation_period)
        
        if len(recent_data) < self.min_consolidation_period:
            return False
        
        # Calculate range as percentage of price
        high = recent_data['high'].max()
        low = recent_data['low'].min()
        avg_price = recent_data['close'].mean()
        
        if avg_price == 0:
            return False
        
        range_pct = (high - low) / avg_price
        
        # Check if range is within consolidation threshold
        ticker = data.index.get_level_values('ticker')[0]
        typical_range = self.typical_consolidation_range.get(ticker, self.max_consolidation_range)
        
        return range_pct <= typical_range
    
    def _check_volatility_expansion(self, data: pd.DataFrame) -> bool:
        """
        Check if volatility is expanding using pre-computed volatility feature.
        """
        if len(data) < 2:
            return True  # Can't determine, assume True
        
        # Use pre-computed volatility if available
        if self.volatility_feature in data.columns:
            recent_vols = data[self.volatility_feature].tail(2)
            
            if len(recent_vols) == 2 and not recent_vols.isna().any():
                # Check if volatility is increasing
                return recent_vols.iloc[-1] > recent_vols.iloc[-2] * 1.1  # 10% expansion
        
        # Fallback: calculate from returns
        if len(data) < self.lookback_period * 2:
            return True
        
        # Recent volatility (short period)
        recent_returns = data['close'].tail(self.lookback_period // 2).pct_change()
        recent_vol = recent_returns.std()
        
        # Historical volatility (longer period)
        hist_returns = data['close'].tail(self.lookback_period).pct_change()
        hist_vol = hist_returns.std()
        
        if hist_vol == 0:
            return True
        
        # Volatility should be expanding (recent > historical)
        return recent_vol > hist_vol * 1.1  # 10% expansion
    
    def _detect_consolidation_periods(self, data: pd.DataFrame) -> List[float]:
        """
        Detect historical consolidation periods and their ranges.
        """
        consolidation_ranges = []
        
        # Rolling window to find consolidation periods
        window_size = self.min_consolidation_period
        
        for i in range(len(data) - window_size):
            window = data.iloc[i:i+window_size]
            
            high = window['high'].max()
            low = window['low'].min()
            avg_price = window['close'].mean()
            
            if avg_price > 0:
                range_pct = (high - low) / avg_price
                
                # Consider it consolidation if range is tight
                if range_pct <= self.max_consolidation_range:
                    consolidation_ranges.append(range_pct)
        
        return consolidation_ranges
    
    def _analyze_historical_breakouts(self, data: pd.DataFrame) -> Tuple[List[int], List[bool]]:
        """
        Analyze historical breakouts to calculate success rate.
        """
        signals = []
        outcomes = []
        
        # Need enough data for analysis
        if len(data) < self.lookback_period + 10:
            return signals, outcomes
        
        # Simulate historical breakouts (simplified)
        for i in range(self.lookback_period, len(data) - 5):
            historical_data = data.iloc[:i]
            current_price = data.iloc[i]['close']
            
            # Detect breakout
            if self.breakout_method == 'donchian':
                signal, _ = self._detect_donchian_breakout(historical_data, current_price)
            elif self.breakout_method == 'bollinger':
                signal, _ = self._detect_bollinger_breakout(historical_data, current_price)
            else:
                signal, _ = self._detect_range_breakout(historical_data, current_price)
            
            if signal != 0:
                signals.append(signal)
                
                # Check if breakout was profitable (5 days forward)
                entry_price = current_price
                exit_price = data.iloc[i+5]['close']
                
                if pd.isna(exit_price):
                    continue
                
                if signal == 1:
                    # Long position
                    profitable = exit_price > entry_price
                else:
                    # Short position
                    profitable = exit_price < entry_price
                
                outcomes.append(profitable)
        
        return signals, outcomes
    
    def get_hyperparameter_space(self) -> Dict:
        """Define hyperparameter search space for optimization."""
        return {
            'lookback_period': {
                'type': 'categorical',
                'values': [10, 15, 20, 30, 40],
                'default': 20,
                'description': 'Period for identifying support/resistance',
                'affects_features': True,
                'group': 'detection'
            },
            'breakout_method': {
                'type': 'categorical',
                'values': ['donchian', 'bollinger', 'range'],
                'default': 'donchian',
                'description': 'Method for detecting breakouts',
                'group': 'detection'
            },
            'breakout_threshold': {
                'type': 'float',
                'range': [0.005, 0.03],
                'step': 0.005,
                'default': 0.01,
                'description': 'Minimum breakout threshold (percentage)',
                'group': 'detection'
            },
            'use_atr_threshold': {
                'type': 'categorical',
                'values': [True, False],
                'default': True,
                'description': 'Use ATR-based dynamic thresholds',
                'affects_features': True,
                'group': 'detection'
            },
            'atr_multiplier': {
                'type': 'float',
                'range': [1.0, 3.0],
                'step': 0.25,
                'default': 1.5,
                'description': 'ATR multiplier for threshold',
                'group': 'detection'
            },
            'require_volume_confirmation': {
                'type': 'categorical',
                'values': [True, False],
                'default': True,
                'description': 'Require volume confirmation',
                'affects_features': True,
                'group': 'confirmation'
            },
            'volume_threshold': {
                'type': 'float',
                'range': [1.2, 2.5],
                'step': 0.1,
                'default': 1.5,
                'description': 'Minimum volume ratio for confirmation',
                'group': 'confirmation'
            },
            'require_volatility_expansion': {
                'type': 'categorical',
                'values': [True, False],
                'default': False,
                'description': 'Require volatility expansion',
                'affects_features': True,
                'group': 'confirmation'
            },
            'min_consolidation_period': {
                'type': 'int',
                'range': [3, 10],
                'default': 5,
                'description': 'Minimum consolidation bars',
                'group': 'consolidation'
            },
            'max_consolidation_range': {
                'type': 'float',
                'range': [0.02, 0.10],
                'step': 0.01,
                'default': 0.05,
                'description': 'Maximum consolidation range (percentage)',
                'group': 'consolidation'
            },
            'bb_period': {
                'type': 'int',
                'range': [15, 30],
                'default': 20,
                'description': 'Bollinger Band period (if using bollinger method)',
                'affects_features': True,
                'group': 'bollinger'
            },
            'bb_std': {
                'type': 'float',
                'range': [1.5, 3.0],
                'step': 0.25,
                'default': 2.0,
                'description': 'Bollinger Band standard deviations',
                'affects_features': True,
                'group': 'bollinger'
            }
        }
    
    def _get_model_state(self) -> Dict:
        """Get complete model state for serialization."""
        return {
            'lookback_period': self.lookback_period,
            'breakout_method': self.breakout_method,
            'require_volume_confirmation': self.require_volume_confirmation,
            'volume_threshold': self.volume_threshold,
            'require_volatility_expansion': self.require_volatility_expansion,
            'min_consolidation_period': self.min_consolidation_period,
            'max_consolidation_range': self.max_consolidation_range,
            'breakout_threshold': self.breakout_threshold,
            'use_atr_threshold': self.use_atr_threshold,
            'atr_multiplier': self.atr_multiplier,
            'bb_period': self.bb_period,
            'bb_std': self.bb_std,
            'average_true_range': self.average_true_range,
            'typical_consolidation_range': self.typical_consolidation_range,
            'average_volume': self.average_volume,
            'breakout_success_rate': self.breakout_success_rate,
            'optimal_thresholds': self.optimal_thresholds
        }
    
    def _set_model_state(self, state: Dict) -> None:
        """Restore model state from serialization."""
        self.lookback_period = state.get('lookback_period', 20)
        self.breakout_method = state.get('breakout_method', 'donchian')
        self.require_volume_confirmation = state.get('require_volume_confirmation', True)
        self.volume_threshold = state.get('volume_threshold', 1.5)
        self.require_volatility_expansion = state.get('require_volatility_expansion', False)
        self.min_consolidation_period = state.get('min_consolidation_period', 5)
        self.max_consolidation_range = state.get('max_consolidation_range', 0.05)
        self.breakout_threshold = state.get('breakout_threshold', 0.01)
        self.use_atr_threshold = state.get('use_atr_threshold', True)
        self.atr_multiplier = state.get('atr_multiplier', 1.5)
        self.bb_period = state.get('bb_period', 20)
        self.bb_std = state.get('bb_std', 2.0)
        self.average_true_range = state.get('average_true_range', {})
        self.typical_consolidation_range = state.get('typical_consolidation_range', {})
        self.average_volume = state.get('average_volume', {})
        self.breakout_success_rate = state.get('breakout_success_rate', {})
        self.optimal_thresholds = state.get('optimal_thresholds', {})
        
        # Update feature names
        self._update_feature_names()


# Register the model with the factory
ModelFactory.register('BreakoutModel', BreakoutModel)
ModelFactory.register('Breakout', BreakoutModel)
