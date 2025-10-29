"""
Feature Engine - Complete Implementation
=========================================

Handles feature calculation and management for the quantitative trading framework.
Supports parameterized features (e.g., SMA_20, RSI_14) with efficient caching.
"""

import numpy as np
import pandas as pd
import logging
from typing import List, Dict, Tuple, Optional, Callable, Any
from dataclasses import dataclass
import re
from functools import lru_cache
import warnings

warnings.filterwarnings('ignore')


# ============================================================================
# FEATURE METADATA
# ============================================================================

@dataclass
class FeatureMetadata:
    """Metadata for a feature definition."""
    base_name: str
    compute_fn: Callable
    dependencies: List[str]
    lookback: int
    parameters: List[str]
    description: str
    output_type: str = 'float'
    output_range: Optional[Tuple[float, float]] = None


# ============================================================================
# FEATURE ENGINE
# ============================================================================

class FeatureEngine:
    """
    Calculate and manage technical features.
    
    Features are computed on-demand with caching for efficiency.
    Supports parameterized features like SMA_20, RSI_14, etc.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize feature engine.
        
        Args:
            config: Optional configuration dictionary
        """
        self.config = config or {}
        self.feature_registry: Dict[str, FeatureMetadata] = {}
        self.feature_cache: Dict[str, pd.DataFrame] = {}
        self.logger = logging.getLogger(__name__)
        
        # Settings
        self.cache_features = self.config.get('cache_features', True)
        self.lazy_computation = self.config.get('lazy_computation', True)
        
        # Register default features
        self._register_default_features()
        
        self.logger.info(f"Feature engine initialized with {len(self.feature_registry)} features")
    
    def compute_features(self, data: pd.DataFrame,
                        feature_list: List[str]) -> pd.DataFrame:
        """
        Compute requested features and add to dataframe.
        
        Args:
            data: DataFrame with MultiIndex (date, ticker) and OHLCV data
            feature_list: List of features to compute (e.g., ['SMA_20', 'RSI_14'])
            
        Returns:
            DataFrame with original data plus computed features
        """
        if not feature_list:
            return data
        
        self.logger.debug(f"Computing {len(feature_list)} features")
        
        result = data.copy()
        
        # Sort features by dependency order
        sorted_features = self._resolve_dependencies(feature_list)
        
        for feature_name in sorted_features:
            # Skip if already exists
            if feature_name in result.columns:
                self.logger.debug(f"Feature {feature_name} already exists, skipping")
                continue
            
            # Parse feature name and parameters
            base_name, params = self.parse_feature_name(feature_name)
            
            if base_name not in self.feature_registry:
                self.logger.warning(f"Unknown feature: {base_name}, skipping")
                continue
            
            # Check cache
            cache_key = f"{feature_name}_{id(data)}"
            if self.cache_features and cache_key in self.feature_cache:
                self.logger.debug(f"Using cached {feature_name}")
                result[feature_name] = self.feature_cache[cache_key]
                continue
            
            # Compute feature
            try:
                metadata = self.feature_registry[base_name]
                
                # Check dependencies are available
                for dep in metadata.dependencies:
                    if dep not in result.columns:
                        raise ValueError(f"Missing dependency '{dep}' for feature '{feature_name}'")
                
                # Compute feature for all tickers
                feature_data = self._compute_feature_vectorized(
                    result, base_name, params
                )
                
                result[feature_name] = feature_data
                
                # Cache result
                if self.cache_features:
                    self.feature_cache[cache_key] = feature_data
                
                self.logger.debug(f"Computed {feature_name}")
                
            except Exception as e:
                self.logger.error(f"Error computing {feature_name}: {e}")
                # Create NaN column as fallback
                result[feature_name] = np.nan
        
        return result
    
    def parse_feature_name(self, feature_str: str) -> Tuple[str, Dict[str, Any]]:
        """
        Parse feature string into base name and parameters.
        
        Examples:
            'SMA_20' -> ('SMA', {'period': 20})
            'EMA_50' -> ('EMA', {'period': 50})
            'BB_upper_20' -> ('BB_upper', {'period': 20})
            'Volatility_30D' -> ('Volatility', {'period': 30})
            
        Args:
            feature_str: Feature string to parse
            
        Returns:
            (base_name, parameters) tuple
        """
        # Pattern 1: NAME_NUMBER (e.g., SMA_20, RSI_14)
        match = re.match(r'^([A-Za-z_]+)_(\d+)$', feature_str)
        if match:
            base_name = match.group(1)
            period = int(match.group(2))
            return base_name, {'period': period}
        
        # Pattern 2: NAME_NUMBER_SUFFIX (e.g., Volatility_20D)
        match = re.match(r'^([A-Za-z_]+)_(\d+)([A-Za-z]+)$', feature_str)
        if match:
            base_name = match.group(1)
            period = int(match.group(2))
            suffix = match.group(3)
            return base_name, {'period': period, 'suffix': suffix}
        
        # Pattern 3: NAME_TYPE_NUMBER (e.g., BB_upper_20, BB_lower_20)
        match = re.match(r'^([A-Za-z]+)_(upper|lower|middle)_(\d+)$', feature_str)
        if match:
            base_name = f"{match.group(1)}_{match.group(2)}"
            period = int(match.group(3))
            return base_name, {'period': period}
        
        # Pattern 4: No parameters (e.g., MACD, OBV)
        return feature_str, {}
    
    def register_feature(self, base_name: str, compute_fn: Callable,
                        dependencies: List[str], lookback: int,
                        parameters: Optional[List[str]] = None,
                        description: str = "",
                        output_type: str = 'float',
                        output_range: Optional[Tuple[float, float]] = None) -> None:
        """
        Register a new feature.
        
        Args:
            base_name: Base name of feature (e.g., 'SMA')
            compute_fn: Function to compute feature
            dependencies: List of required columns
            lookback: Minimum lookback period needed
            parameters: List of parameter names
            description: Feature description
            output_type: Type of output ('float', 'int', 'categorical')
            output_range: Optional (min, max) range for validation
        """
        metadata = FeatureMetadata(
            base_name=base_name,
            compute_fn=compute_fn,
            dependencies=dependencies,
            lookback=lookback,
            parameters=parameters or ['period'],
            description=description,
            output_type=output_type,
            output_range=output_range
        )
        
        self.feature_registry[base_name] = metadata
        self.logger.debug(f"Registered feature: {base_name}")
    
    def get_required_lookback(self, feature_list: List[str]) -> int:
        """
        Calculate maximum lookback required for features.
        
        Args:
            feature_list: List of features
            
        Returns:
            Maximum lookback period in days
        """
        max_lookback = 0
        
        for feature_name in feature_list:
            base_name, params = self.parse_feature_name(feature_name)
            
            if base_name in self.feature_registry:
                metadata = self.feature_registry[base_name]
                
                # Base lookback
                lookback = metadata.lookback
                
                # Add period if it's a parameter
                period = params.get('period', 0)
                if period:
                    lookback = max(lookback, period * 2)  # Safe margin
                
                max_lookback = max(max_lookback, lookback)
        
        return max_lookback
    
    def validate_feature_list(self, features: List[str]) -> Tuple[bool, List[str]]:
        """
        Validate that all features can be computed.
        
        Args:
            features: List of features to validate
            
        Returns:
            (is_valid, error_messages) tuple
        """
        errors = []
        
        for feature_name in features:
            base_name, params = self.parse_feature_name(feature_name)
            
            if base_name not in self.feature_registry:
                errors.append(f"Unknown feature: {feature_name}")
        
        return len(errors) == 0, errors
    
    def list_available_features(self) -> List[str]:
        """Get list of all available base features."""
        return sorted(self.feature_registry.keys())
    
    def get_feature_info(self, base_name: str) -> Dict:
        """
        Get information about a feature.
        
        Args:
            base_name: Base feature name
            
        Returns:
            Dictionary with feature information
        """
        if base_name not in self.feature_registry:
            raise ValueError(f"Unknown feature: {base_name}")
        
        metadata = self.feature_registry[base_name]
        
        return {
            'base_name': metadata.base_name,
            'dependencies': metadata.dependencies,
            'lookback': metadata.lookback,
            'parameters': metadata.parameters,
            'description': metadata.description,
            'output_type': metadata.output_type,
            'output_range': metadata.output_range
        }
    
    def _compute_feature_vectorized(self, data: pd.DataFrame,
                                   base_name: str, params: Dict) -> pd.Series:
        """
        Compute feature using vectorized operations across all tickers.
        
        Args:
            data: Input DataFrame
            base_name: Base feature name
            params: Feature parameters
            
        Returns:
            Series with computed feature values
        """
        metadata = self.feature_registry[base_name]
        compute_fn = metadata.compute_fn
        
        # Call compute function
        result = compute_fn(data, **params)
        
        return result
    
    def _resolve_dependencies(self, feature_list: List[str]) -> List[str]:
        """
        Resolve feature dependencies and return sorted list.
        
        Args:
            feature_list: List of features to compute
            
        Returns:
            List sorted by dependency order
        """
        # Simple topological sort
        # For now, just return original list since most features are independent
        # In production, implement proper dependency graph resolution
        return feature_list
    
    def clear_cache(self):
        """Clear feature cache."""
        self.feature_cache.clear()
        self.logger.info("Feature cache cleared")
    
    # ========================================================================
    # DEFAULT FEATURE IMPLEMENTATIONS
    # ========================================================================
    
    def _register_default_features(self):
        """Register all default technical indicators."""
        
        # Moving Averages
        self._register_moving_averages()
        
        # Momentum Indicators
        self._register_momentum_indicators()
        
        # Volatility Indicators
        self._register_volatility_indicators()
        
        # Trend Indicators
        self._register_trend_indicators()
        
        # Volume Indicators
        self._register_volume_indicators()
        
        # Statistical Features
        self._register_statistical_features()
        
        # Price Patterns
        self._register_price_patterns()
    
    def _register_moving_averages(self):
        """Register moving average features."""
        
        # Simple Moving Average
        def compute_sma(data: pd.DataFrame, period: int = 20, **kwargs) -> pd.Series:
            return data.groupby(level='ticker')['close'].transform(
                lambda x: x.rolling(window=period, min_periods=1).mean()
            )
        
        self.register_feature(
            'SMA', compute_sma, ['close'], 0,
            description='Simple Moving Average'
        )
        
        # Exponential Moving Average
        def compute_ema(data: pd.DataFrame, period: int = 20, **kwargs) -> pd.Series:
            return data.groupby(level='ticker')['close'].transform(
                lambda x: x.ewm(span=period, adjust=False).mean()
            )
        
        self.register_feature(
            'EMA', compute_ema, ['close'], 0,
            description='Exponential Moving Average'
        )
        
        # Weighted Moving Average
        def compute_wma(data: pd.DataFrame, period: int = 20, **kwargs) -> pd.Series:
            def wma(x):
                weights = np.arange(1, period + 1)
                return x.rolling(window=period).apply(
                    lambda vals: np.dot(vals, weights[-len(vals):]) / weights[-len(vals):].sum()
                    if len(vals) == period else np.nan,
                    raw=True
                )
            
            return data.groupby(level='ticker')['close'].transform(wma)
        
        self.register_feature(
            'WMA', compute_wma, ['close'], 0,
            description='Weighted Moving Average'
        )
    
    def _register_momentum_indicators(self):
        """Register momentum indicators."""
        
        # RSI (Relative Strength Index)
        def compute_rsi(data: pd.DataFrame, period: int = 14, **kwargs) -> pd.Series:
            def calc_rsi(prices):
                delta = prices.diff()
                gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
                loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
                rs = gain / loss
                return 100 - (100 / (1 + rs))
            
            return data.groupby(level='ticker')['close'].transform(calc_rsi)
        
        self.register_feature(
            'RSI', compute_rsi, ['close'], 0,
            description='Relative Strength Index',
            output_range=(0, 100)
        )
        
        # Rate of Change
        def compute_roc(data: pd.DataFrame, period: int = 20, **kwargs) -> pd.Series:
            return data.groupby(level='ticker')['close'].transform(
                lambda x: ((x - x.shift(period)) / x.shift(period)) * 100
            )
        
        self.register_feature(
            'ROC', compute_roc, ['close'], 0,
            description='Rate of Change (percentage)'
        )
        
        # Momentum
        def compute_momentum(data: pd.DataFrame, period: int = 10, **kwargs) -> pd.Series:
            return data.groupby(level='ticker')['close'].transform(
                lambda x: x - x.shift(period)
            )
        
        self.register_feature(
            'MOM', compute_momentum, ['close'], 0,
            description='Momentum'
        )
        
        # MACD
        def compute_macd(data: pd.DataFrame, **kwargs) -> pd.Series:
            fast_period = kwargs.get('fast_period', 12)
            slow_period = kwargs.get('slow_period', 26)
            
            def calc_macd(prices):
                ema_fast = prices.ewm(span=fast_period, adjust=False).mean()
                ema_slow = prices.ewm(span=slow_period, adjust=False).mean()
                return ema_fast - ema_slow
            
            return data.groupby(level='ticker')['close'].transform(calc_macd)
        
        self.register_feature(
            'MACD', compute_macd, ['close'], 0,
            parameters=['fast_period', 'slow_period'],
            description='MACD Line'
        )
        
        # MACD Signal
        def compute_macd_signal(data: pd.DataFrame, **kwargs) -> pd.Series:
            signal_period = kwargs.get('signal_period', 9)
            
            # First compute MACD
            macd = compute_macd(data, **kwargs)
            
            # Then compute signal line
            return macd.groupby(level='ticker').transform(
                lambda x: x.ewm(span=signal_period, adjust=False).mean()
            )
        
        self.register_feature(
            'MACD_signal', compute_macd_signal, ['close'], 0,
            parameters=['signal_period'],
            description='MACD Signal Line'
        )
        
        # MACD Histogram
        def compute_macd_hist(data: pd.DataFrame, **kwargs) -> pd.Series:
            macd = compute_macd(data, **kwargs)
            signal = compute_macd_signal(data, **kwargs)
            return macd - signal
        
        self.register_feature(
            'MACD_hist', compute_macd_hist, ['close'], 0,
            description='MACD Histogram'
        )
    
    def _register_volatility_indicators(self):
        """Register volatility indicators."""
        
        # Historical Volatility
        def compute_volatility(data: pd.DataFrame, period: int = 20, **kwargs) -> pd.Series:
            annualization = kwargs.get('annualization_factor', 252)
            
            return data.groupby(level='ticker')['close'].transform(
                lambda x: x.pct_change().rolling(window=period).std() * np.sqrt(annualization)
            )
        
        self.register_feature(
            'Volatility', compute_volatility, ['close'], 0,
            description='Annualized Historical Volatility'
        )
        
        # ATR (Average True Range)
        def compute_atr(data: pd.DataFrame, period: int = 14, **kwargs) -> pd.Series:
            def calc_atr(group):
                high = group['high']
                low = group['low']
                close_prev = group['close'].shift(1)
                
                tr1 = high - low
                tr2 = (high - close_prev).abs()
                tr3 = (low - close_prev).abs()
                
                tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
                atr = tr.rolling(window=period).mean()
                
                return atr
            
            return data.groupby(level='ticker').apply(calc_atr).droplevel(0)
        
        self.register_feature(
            'ATR', compute_atr, ['high', 'low', 'close'], 0,
            description='Average True Range'
        )
        
        # Bollinger Bands - Upper
        def compute_bb_upper(data: pd.DataFrame, period: int = 20, **kwargs) -> pd.Series:
            num_std = kwargs.get('num_std', 2.0)
            
            def calc_bb_upper(prices):
                sma = prices.rolling(window=period).mean()
                std = prices.rolling(window=period).std()
                return sma + (num_std * std)
            
            return data.groupby(level='ticker')['close'].transform(calc_bb_upper)
        
        self.register_feature(
            'BB_upper', compute_bb_upper, ['close'], 0,
            description='Bollinger Band Upper'
        )
        
        # Bollinger Bands - Middle
        def compute_bb_middle(data: pd.DataFrame, period: int = 20, **kwargs) -> pd.Series:
            return data.groupby(level='ticker')['close'].transform(
                lambda x: x.rolling(window=period).mean()
            )
        
        self.register_feature(
            'BB_middle', compute_bb_middle, ['close'], 0,
            description='Bollinger Band Middle (SMA)'
        )
        
        # Bollinger Bands - Lower
        def compute_bb_lower(data: pd.DataFrame, period: int = 20, **kwargs) -> pd.Series:
            num_std = kwargs.get('num_std', 2.0)
            
            def calc_bb_lower(prices):
                sma = prices.rolling(window=period).mean()
                std = prices.rolling(window=period).std()
                return sma - (num_std * std)
            
            return data.groupby(level='ticker')['close'].transform(calc_bb_lower)
        
        self.register_feature(
            'BB_lower', compute_bb_lower, ['close'], 0,
            description='Bollinger Band Lower'
        )
        
        # Bollinger Band Width
        def compute_bb_width(data: pd.DataFrame, period: int = 20, **kwargs) -> pd.Series:
            upper = compute_bb_upper(data, period, **kwargs)
            lower = compute_bb_lower(data, period, **kwargs)
            middle = compute_bb_middle(data, period, **kwargs)
            
            return (upper - lower) / middle
        
        self.register_feature(
            'BB_width', compute_bb_width, ['close'], 0,
            description='Bollinger Band Width (normalized)'
        )
    
    def _register_trend_indicators(self):
        """Register trend indicators."""
        
        # ADX (Average Directional Index)
        def compute_adx(data: pd.DataFrame, period: int = 14, **kwargs) -> pd.Series:
            def calc_adx(group):
                high = group['high']
                low = group['low']
                close = group['close']
                
                # Calculate +DM and -DM
                high_diff = high.diff()
                low_diff = -low.diff()
                
                plus_dm = high_diff.where((high_diff > low_diff) & (high_diff > 0), 0)
                minus_dm = low_diff.where((low_diff > high_diff) & (low_diff > 0), 0)
                
                # Calculate TR
                high_low = high - low
                high_close = (high - close.shift()).abs()
                low_close = (low - close.shift()).abs()
                tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
                
                # Calculate smoothed values
                atr = tr.rolling(window=period).mean()
                plus_di = 100 * (plus_dm.rolling(window=period).mean() / atr)
                minus_di = 100 * (minus_dm.rolling(window=period).mean() / atr)
                
                # Calculate DX and ADX
                dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
                adx = dx.rolling(window=period).mean()
                
                return adx
            
            return data.groupby(level='ticker').apply(calc_adx).droplevel(0)
        
        self.register_feature(
            'ADX', compute_adx, ['high', 'low', 'close'], 0,
            description='Average Directional Index',
            output_range=(0, 100)
        )
        
        # +DI
        def compute_plus_di(data: pd.DataFrame, period: int = 14, **kwargs) -> pd.Series:
            def calc_plus_di(group):
                high = group['high']
                low = group['low']
                close = group['close']
                
                high_diff = high.diff()
                low_diff = -low.diff()
                
                plus_dm = high_diff.where((high_diff > low_diff) & (high_diff > 0), 0)
                
                high_low = high - low
                high_close = (high - close.shift()).abs()
                low_close = (low - close.shift()).abs()
                tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
                
                atr = tr.rolling(window=period).mean()
                plus_di = 100 * (plus_dm.rolling(window=period).mean() / atr)
                
                return plus_di
            
            return data.groupby(level='ticker').apply(calc_plus_di).droplevel(0)
        
        self.register_feature(
            'Plus_DI', compute_plus_di, ['high', 'low', 'close'], 0,
            description='Plus Directional Indicator'
        )
        
        # -DI
        def compute_minus_di(data: pd.DataFrame, period: int = 14, **kwargs) -> pd.Series:
            def calc_minus_di(group):
                high = group['high']
                low = group['low']
                close = group['close']
                
                high_diff = high.diff()
                low_diff = -low.diff()
                
                minus_dm = low_diff.where((low_diff > high_diff) & (low_diff > 0), 0)
                
                high_low = high - low
                high_close = (high - close.shift()).abs()
                low_close = (low - close.shift()).abs()
                tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
                
                atr = tr.rolling(window=period).mean()
                minus_di = 100 * (minus_dm.rolling(window=period).mean() / atr)
                
                return minus_di
            
            return data.groupby(level='ticker').apply(calc_minus_di).droplevel(0)
        
        self.register_feature(
            'Minus_DI', compute_minus_di, ['high', 'low', 'close'], 0,
            description='Minus Directional Indicator'
        )
    
    def _register_volume_indicators(self):
        """Register volume indicators."""
        
        # Volume SMA
        def compute_volume_sma(data: pd.DataFrame, period: int = 20, **kwargs) -> pd.Series:
            return data.groupby(level='ticker')['volume'].transform(
                lambda x: x.rolling(window=period).mean()
            )
        
        self.register_feature(
            'Volume_SMA', compute_volume_sma, ['volume'], 0,
            description='Volume Simple Moving Average'
        )
        
        # Volume Ratio
        def compute_volume_ratio(data: pd.DataFrame, period: int = 20, **kwargs) -> pd.Series:
            vol_sma = compute_volume_sma(data, period, **kwargs)
            return data['volume'] / vol_sma
        
        self.register_feature(
            'Volume_Ratio', compute_volume_ratio, ['volume'], 0,
            description='Current Volume / Average Volume'
        )
        
        # OBV (On-Balance Volume)
        def compute_obv(data: pd.DataFrame, **kwargs) -> pd.Series:
            def calc_obv(group):
                close = group['close']
                volume = group['volume']
                
                obv = (np.sign(close.diff()) * volume).fillna(0).cumsum()
                return obv
            
            return data.groupby(level='ticker').apply(calc_obv).droplevel(0)
        
        self.register_feature(
            'OBV', compute_obv, ['close', 'volume'], 0,
            parameters=[],
            description='On-Balance Volume'
        )
    
    def _register_statistical_features(self):
        """Register statistical features."""
        
        # Z-Score
        def compute_zscore(data: pd.DataFrame, period: int = 20, **kwargs) -> pd.Series:
            def calc_zscore(prices):
                mean = prices.rolling(window=period).mean()
                std = prices.rolling(window=period).std()
                return (prices - mean) / std
            
            return data.groupby(level='ticker')['close'].transform(calc_zscore)
        
        self.register_feature(
            'Z_Score', compute_zscore, ['close'], 0,
            description='Z-Score (standardized price)'
        )
        
        # Skewness
        def compute_skewness(data: pd.DataFrame, period: int = 20, **kwargs) -> pd.Series:
            return data.groupby(level='ticker')['close'].transform(
                lambda x: x.pct_change().rolling(window=period).skew()
            )
        
        self.register_feature(
            'Skewness', compute_skewness, ['close'], 0,
            description='Rolling skewness of returns'
        )
        
        # Kurtosis
        def compute_kurtosis(data: pd.DataFrame, period: int = 20, **kwargs) -> pd.Series:
            return data.groupby(level='ticker')['close'].transform(
                lambda x: x.pct_change().rolling(window=period).kurt()
            )
        
        self.register_feature(
            'Kurtosis', compute_kurtosis, ['close'], 0,
            description='Rolling kurtosis of returns'
        )
    
    def _register_price_patterns(self):
        """Register price pattern features."""
        
        # High/Low over period
        def compute_high(data: pd.DataFrame, period: int = 20, **kwargs) -> pd.Series:
            return data.groupby(level='ticker')['high'].transform(
                lambda x: x.rolling(window=period).max()
            )
        
        self.register_feature(
            'High', compute_high, ['high'], 0,
            description='Highest high over period'
        )
        
        def compute_low(data: pd.DataFrame, period: int = 20, **kwargs) -> pd.Series:
            return data.groupby(level='ticker')['low'].transform(
                lambda x: x.rolling(window=period).min()
            )
        
        self.register_feature(
            'Low', compute_low, ['low'], 0,
            description='Lowest low over period'
        )
        
        # Forward Returns (for labels)
        def compute_forward_return(data: pd.DataFrame, period: int = 1, **kwargs) -> pd.Series:
            return data.groupby(level='ticker')['close'].transform(
                lambda x: x.pct_change(period).shift(-period)
            )
        
        self.register_feature(
            'Forward_Return', compute_forward_return, ['close'], 0,
            description='Forward return (for labels)'
        )


# ============================================================================
# FEATURE PIPELINE
# ============================================================================

class FeaturePipeline:
    """
    Define and execute feature engineering pipelines.
    """
    
    def __init__(self, feature_engine: FeatureEngine):
        self.feature_engine = feature_engine
        self.logger = logging.getLogger(__name__)
    
    def create_pipeline(self, pipeline_config: Dict) -> List[str]:
        """
        Create feature list from pipeline configuration.
        
        Args:
            pipeline_config: Configuration with steps
            
        Returns:
            List of feature names
        """
        features = []
        
        for step in pipeline_config.get('steps', []):
            step_type = step.get('type')
            
            if step_type == 'base_features':
                # Just OHLCV columns
                features.extend(step.get('features', []))
            
            elif step_type == 'feature_group':
                # Predefined feature groups
                group_name = step.get('group')
                group_features = self._get_feature_group(group_name)
                features.extend(group_features)
            
            elif step_type == 'custom_features':
                # Specific features
                features.extend(step.get('features', []))
            
            elif step_type == 'derived_features':
                # Features derived from others
                features.extend(step.get('features', []))
        
        return features
    
    def _get_feature_group(self, group_name: str) -> List[str]:
        """Get predefined feature group."""
        groups = {
            'basic_trend': [
                'SMA_50', 'SMA_200', 'EMA_20', 'MACD', 'MACD_signal', 'MACD_hist'
            ],
            'momentum': [
                'RSI_14', 'RSI_28', 'ROC_20', 'MOM_10'
            ],
            'volatility': [
                'Volatility_20', 'ATR_14', 'BB_upper_20', 'BB_lower_20', 'BB_middle_20'
            ],
            'volume': [
                'Volume_SMA_20', 'Volume_Ratio_20', 'OBV'
            ],
            'statistical': [
                'Z_Score_20', 'Skewness_20', 'Kurtosis_20'
            ]
        }
        
        return groups.get(group_name, [])


# ============================================================================
# FEATURE VALIDATOR
# ============================================================================

class FeatureValidator:
    """
    Validate computed features for quality and correctness.
    """
    
    def __init__(self, feature_engine: FeatureEngine):
        self.feature_engine = feature_engine
        self.logger = logging.getLogger(__name__)
    
    def validate_features(self, data: pd.DataFrame,
                         feature_list: List[str]) -> Dict:
        """
        Validate all features in dataframe.
        
        Args:
            data: DataFrame with computed features
            feature_list: List of features to validate
            
        Returns:
            Dictionary with validation results
        """
        results = {
            'valid': True,
            'warnings': [],
            'errors': [],
            'feature_stats': {}
        }
        
        for feature_name in feature_list:
            if feature_name not in data.columns:
                results['errors'].append(f"Feature {feature_name} not found in data")
                results['valid'] = False
                continue
            
            # Get feature info
            base_name, _ = self.feature_engine.parse_feature_name(feature_name)
            
            if base_name not in self.feature_engine.feature_registry:
                results['warnings'].append(f"No metadata for {feature_name}")
                continue
            
            metadata = self.feature_engine.feature_registry[base_name]
            feature_data = data[feature_name]
            
            # Check for all NaN
            if feature_data.isna().all():
                results['errors'].append(f"Feature {feature_name} is all NaN")
                results['valid'] = False
                continue
            
            # Check NaN percentage
            nan_pct = feature_data.isna().mean() * 100
            if nan_pct > 50:
                results['warnings'].append(
                    f"Feature {feature_name} has {nan_pct:.1f}% NaN values"
                )
            
            # Check range if specified
            if metadata.output_range:
                min_val, max_val = metadata.output_range
                
                if min_val is not None:
                    out_of_range = (feature_data < min_val).sum()
                    if out_of_range > 0:
                        results['warnings'].append(
                            f"Feature {feature_name} has {out_of_range} values below {min_val}"
                        )
                
                if max_val is not None:
                    out_of_range = (feature_data > max_val).sum()
                    if out_of_range > 0:
                        results['warnings'].append(
                            f"Feature {feature_name} has {out_of_range} values above {max_val}"
                        )
            
            # Check for infinite values
            inf_count = np.isinf(feature_data).sum()
            if inf_count > 0:
                results['errors'].append(
                    f"Feature {feature_name} has {inf_count} infinite values"
                )
                results['valid'] = False
            
            # Store statistics
            results['feature_stats'][feature_name] = {
                'mean': feature_data.mean(),
                'std': feature_data.std(),
                'min': feature_data.min(),
                'max': feature_data.max(),
                'nan_pct': nan_pct
            }
        
        return results


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    """Example usage of feature engine."""
    
    import logging
    from datetime import datetime
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Create sample data
    print("="*60)
    print("Creating sample data...")
    print("="*60)
    
    dates = pd.date_range('2023-01-01', '2023-12-31', freq='D')
    tickers = ['AAPL', 'GOOGL', 'MSFT']
    
    data_list = []
    for ticker in tickers:
        # Generate synthetic price data
        np.random.seed(hash(ticker) % 2**32)
        n_days = len(dates)
        returns = np.random.normal(0.0005, 0.02, n_days)
        prices = 100 * np.exp(np.cumsum(returns))
        
        df = pd.DataFrame({
            'date': dates,
            'ticker': ticker,
            'open': prices * (1 + np.random.uniform(-0.01, 0.01, n_days)),
            'high': prices * (1 + np.random.uniform(0, 0.02, n_days)),
            'low': prices * (1 + np.random.uniform(-0.02, 0, n_days)),
            'close': prices,
            'volume': np.random.randint(1000000, 10000000, n_days),
            'adj_close': prices
        })
        
        data_list.append(df)
    
    data = pd.concat(data_list, ignore_index=True)
    data = data.set_index(['date', 'ticker'])
    
    print(f"Created data: {data.shape}")
    print(f"Columns: {data.columns.tolist()}\n")
    
    # Initialize feature engine
    print("="*60)
    print("Initializing Feature Engine")
    print("="*60)
    
    config = {
        'cache_features': True,
        'lazy_computation': True
    }
    
    feature_engine = FeatureEngine(config)
    
    print(f"Available features: {len(feature_engine.list_available_features())}")
    print(f"Sample features: {feature_engine.list_available_features()[:10]}\n")
    
    # Example 1: Compute basic features
    print("="*60)
    print("Example 1: Computing Basic Features")
    print("="*60)
    
    basic_features = [
        'SMA_20',
        'SMA_50',
        'EMA_20',
        'RSI_14',
        'MACD',
        'MACD_signal',
        'Volatility_20'
    ]
    
    print(f"Computing {len(basic_features)} features...")
    data_with_features = feature_engine.compute_features(data, basic_features)
    
    print(f"Result shape: {data_with_features.shape}")
    print(f"New columns: {[c for c in data_with_features.columns if c not in data.columns]}\n")
    
    print("Sample data:")
    print(data_with_features[['close', 'SMA_20', 'RSI_14', 'MACD']].head(10))
    print()
    
    # Example 2: Compute Bollinger Bands
    print("="*60)
    print("Example 2: Computing Bollinger Bands")
    print("="*60)
    
    bb_features = ['BB_upper_20', 'BB_middle_20', 'BB_lower_20', 'BB_width_20']
    
    data_with_bb = feature_engine.compute_features(data, bb_features)
    
    print("Bollinger Bands for AAPL (last 5 days):")
    aapl_data = data_with_bb.loc[
        data_with_bb.index.get_level_values('ticker') == 'AAPL'
    ].tail(5)
    
    print(aapl_data[['close'] + bb_features])
    print()
    
    # Example 3: Feature parsing
    print("="*60)
    print("Example 3: Feature Name Parsing")
    print("="*60)
    
    test_features = [
        'SMA_20',
        'RSI_14',
        'BB_upper_20',
        'Volatility_30',
        'MACD'
    ]
    
    for feature in test_features:
        base_name, params = feature_engine.parse_feature_name(feature)
        print(f"{feature:20s} -> base: {base_name:15s} params: {params}")
    print()
    
    # Example 4: Feature info
    print("="*60)
    print("Example 4: Feature Information")
    print("="*60)
    
    feature_info = feature_engine.get_feature_info('RSI')
    print("RSI Feature Info:")
    for key, value in feature_info.items():
        print(f"  {key:15s}: {value}")
    print()
    
    # Example 5: Lookback calculation
    print("="*60)
    print("Example 5: Required Lookback")
    print("="*60)
    
    feature_sets = {
        'Short-term': ['SMA_10', 'RSI_14', 'EMA_12'],
        'Medium-term': ['SMA_50', 'BB_middle_20', 'ADX_14'],
        'Long-term': ['SMA_200', 'EMA_100', 'Volatility_60']
    }
    
    for set_name, features in feature_sets.items():
        lookback = feature_engine.get_required_lookback(features)
        print(f"{set_name:15s}: {lookback:3d} days required")
    print()
    
    # Example 6: Feature validation
    print("="*60)
    print("Example 6: Feature Validation")
    print("="*60)
    
    validator = FeatureValidator(feature_engine)
    
    validation_features = ['SMA_20', 'RSI_14', 'MACD', 'Volatility_20']
    data_validated = feature_engine.compute_features(data, validation_features)
    
    results = validator.validate_features(data_validated, validation_features)
    
    print(f"Validation result: {'✓ PASSED' if results['valid'] else '✗ FAILED'}")
    
    if results['warnings']:
        print(f"\nWarnings ({len(results['warnings'])}):")
        for warning in results['warnings'][:5]:  # Show first 5
            print(f"  - {warning}")
    
    if results['errors']:
        print(f"\nErrors ({len(results['errors'])}):")
        for error in results['errors']:
            print(f"  - {error}")
    
    print("\nFeature Statistics:")
    for feature, stats in results['feature_stats'].items():
        print(f"\n{feature}:")
        print(f"  Mean: {stats['mean']:.4f}")
        print(f"  Std:  {stats['std']:.4f}")
        print(f"  Min:  {stats['min']:.4f}")
        print(f"  Max:  {stats['max']:.4f}")
        print(f"  NaN:  {stats['nan_pct']:.2f}%")
    print()
    
    # Example 7: Feature pipeline
    print("="*60)
    print("Example 7: Feature Pipeline")
    print("="*60)
    
    pipeline_config = {
        'steps': [
            {
                'type': 'base_features',
                'features': ['close', 'volume']
            },
            {
                'type': 'feature_group',
                'group': 'basic_trend'
            },
            {
                'type': 'feature_group',
                'group': 'momentum'
            },
            {
                'type': 'custom_features',
                'features': ['BB_upper_20', 'BB_lower_20', 'ATR_14']
            }
        ]
    }
    
    pipeline = FeaturePipeline(feature_engine)
    pipeline_features = pipeline.create_pipeline(pipeline_config)
    
    print(f"Pipeline generated {len(pipeline_features)} features:")
    for i, feature in enumerate(pipeline_features, 1):
        print(f"  {i:2d}. {feature}")
    print()
    
    # Example 8: Performance comparison
    print("="*60)
    print("Example 8: Performance Test")
    print("="*60)
    
    import time
    
    # Large feature set
    large_feature_set = [
        'SMA_10', 'SMA_20', 'SMA_50', 'SMA_200',
        'EMA_12', 'EMA_26', 'EMA_50',
        'RSI_14', 'RSI_28',
        'MACD', 'MACD_signal', 'MACD_hist',
        'BB_upper_20', 'BB_middle_20', 'BB_lower_20',
        'Volatility_20', 'ATR_14',
        'ADX_14', 'Plus_DI_14', 'Minus_DI_14',
        'Volume_SMA_20', 'Volume_Ratio_20'
    ]
    
    # Without cache
    feature_engine.clear_cache()
    start_time = time.time()
    result1 = feature_engine.compute_features(data, large_feature_set)
    time_no_cache = time.time() - start_time
    
    # With cache (second run)
    start_time = time.time()
    result2 = feature_engine.compute_features(data, large_feature_set)
    time_with_cache = time.time() - start_time
    
    print(f"Computing {len(large_feature_set)} features:")
    print(f"  Without cache: {time_no_cache:.3f} seconds")
    print(f"  With cache:    {time_with_cache:.3f} seconds")
    print(f"  Speedup:       {time_no_cache/time_with_cache:.1f}x")
    print()
    
    # Example 9: Custom feature registration
    print("="*60)
    print("Example 9: Custom Feature Registration")
    print("="*60)
    
    # Register a custom feature
    def compute_price_momentum_score(data: pd.DataFrame,
                                     short_period: int = 10,
                                     long_period: int = 30,
                                     **kwargs) -> pd.Series:
        """Custom momentum score combining multiple timeframes."""
        
        def calc_score(prices):
            short_ma = prices.rolling(window=short_period).mean()
            long_ma = prices.rolling(window=long_period).mean()
            
            # Score based on price position relative to MAs
            score = (prices - long_ma) / long_ma * 100
            
            # Boost if short MA above long MA (trend confirmation)
            trend_boost = (short_ma > long_ma).astype(float) * 0.5
            
            return score * (1 + trend_boost)
        
        return data.groupby(level='ticker')['close'].transform(calc_score)
    
    feature_engine.register_feature(
        base_name='Custom_Momentum',
        compute_fn=compute_price_momentum_score,
        dependencies=['close'],
        lookback=0,
        parameters=['short_period', 'long_period'],
        description='Custom momentum score with trend confirmation'
    )
    
    print("Registered custom feature: Custom_Momentum")
    
    # Compute custom feature
    custom_data = feature_engine.compute_features(data, ['Custom_Momentum_10'])
    
    print("\nCustom Momentum Score (last 5 days, AAPL):")
    aapl_custom = custom_data.loc[
        custom_data.index.get_level_values('ticker') == 'AAPL'
    ].tail(5)
    print(aapl_custom[['close', 'Custom_Momentum_10']])
    print()
    
    # Summary
    print("="*60)
    print("Summary")
    print("="*60)
    print(f"Total features registered: {len(feature_engine.list_available_features())}")
    print(f"Features computed: {len([c for c in data_with_features.columns if c not in data.columns])}")
    print(f"Cache size: {len(feature_engine.feature_cache)}")
    print()


# ============================================================================
# TESTING
# ============================================================================

class TestFeatureEngine:
    """
    Unit tests for feature engine.
    
    Usage:
        python -m pytest feature_engine.py
    """
    
    def test_feature_parsing(self):
        """Test feature name parsing."""
        engine = FeatureEngine()
        
        # Test various patterns
        base, params = engine.parse_feature_name('SMA_20')
        assert base == 'SMA'
        assert params['period'] == 20
        
        base, params = engine.parse_feature_name('BB_upper_20')
        assert base == 'BB_upper'
        assert params['period'] == 20
        
        base, params = engine.parse_feature_name('Volatility_30D')
        assert base == 'Volatility'
        assert params['period'] == 30
        assert params['suffix'] == 'D'
    
    def test_sma_calculation(self):
        """Test SMA calculation correctness."""
        engine = FeatureEngine()
        
        # Create simple test data
        dates = pd.date_range('2023-01-01', periods=10)
        data = pd.DataFrame({
            'date': dates,
            'ticker': 'TEST',
            'close': [100, 101, 102, 103, 104, 105, 106, 107, 108, 109],
            'volume': 1000
        })
        data = data.set_index(['date', 'ticker'])
        
        # Compute SMA_5
        result = engine.compute_features(data, ['SMA_5'])
        
        # Check last value (average of last 5)
        expected_last = (105 + 106 + 107 + 108 + 109) / 5
        actual_last = result['SMA_5'].iloc[-1]
        
        assert abs(actual_last - expected_last) < 0.01
    
    def test_rsi_range(self):
        """Test RSI stays within 0-100 range."""
        engine = FeatureEngine()
        
        # Create volatile test data
        dates = pd.date_range('2023-01-01', periods=100)
        np.random.seed(42)
        prices = 100 * np.exp(np.cumsum(np.random.normal(0, 0.05, 100)))
        
        data = pd.DataFrame({
            'date': dates,
            'ticker': 'TEST',
            'close': prices,
            'volume': 1000
        })
        data = data.set_index(['date', 'ticker'])
        
        # Compute RSI
        result = engine.compute_features(data, ['RSI_14'])
        
        # Check range
        rsi_values = result['RSI_14'].dropna()
        assert (rsi_values >= 0).all()
        assert (rsi_values <= 100).all()
    
    def test_lookback_calculation(self):
        """Test lookback calculation."""
        engine = FeatureEngine()
        
        features = ['SMA_20', 'SMA_50', 'EMA_200']
        lookback = engine.get_required_lookback(features)
        
        # Should be at least 400 (200 * 2 for EMA_200)
        assert lookback >= 400
    
    def test_feature_validation(self):
        """Test feature validation."""
        engine = FeatureEngine()
        
        # Valid features
        is_valid, errors = engine.validate_feature_list(['SMA_20', 'RSI_14'])
        assert is_valid
        assert len(errors) == 0
        
        # Invalid features
        is_valid, errors = engine.validate_feature_list(['INVALID_FEATURE'])
        assert not is_valid
        assert len(errors) > 0
    
    def test_caching(self):
        """Test feature caching works."""
        engine = FeatureEngine()
        
        # Create test data
        dates = pd.date_range('2023-01-01', periods=10)
        data = pd.DataFrame({
            'date': dates,
            'ticker': 'TEST',
            'close': range(100, 110),
            'volume': 1000
        })
        data = data.set_index(['date', 'ticker'])
        
        # First computation
        cache_size_before = len(engine.feature_cache)
        result1 = engine.compute_features(data, ['SMA_20'])
        cache_size_after = len(engine.feature_cache)
        
        # Cache should have grown
        assert cache_size_after > cache_size_before
        
        # Second computation (should use cache)
        result2 = engine.compute_features(data, ['SMA_20'])
        cache_size_final = len(engine.feature_cache)
        
        # Cache size should be same
        assert cache_size_final == cache_size_after
        
        # Results should be identical
        pd.testing.assert_series_equal(result1['SMA_20'], result2['SMA_20'])


# ============================================================================
# ADVANCED FEATURES
# ============================================================================

class FeatureImportanceAnalyzer:
    """
    Analyze feature importance for model training.
    """
    
    def __init__(self, feature_engine: FeatureEngine):
        self.feature_engine = feature_engine
        self.logger = logging.getLogger(__name__)
    
    def analyze_correlation(self, data: pd.DataFrame,
                          features: List[str],
                          target: str = 'Forward_Return_1') -> pd.DataFrame:
        """
        Analyze feature correlation with target.
        
        Args:
            data: DataFrame with features
            features: List of features to analyze
            target: Target variable name
            
        Returns:
            DataFrame with correlation analysis
        """
        # Ensure target exists
        if target not in data.columns:
            # Compute it
            data = self.feature_engine.compute_features(data, [target])
        
        # Calculate correlations
        correlations = []
        
        for feature in features:
            if feature not in data.columns:
                continue
            
            corr = data[[feature, target]].corr().iloc[0, 1]
            
            correlations.append({
                'feature': feature,
                'correlation': corr,
                'abs_correlation': abs(corr)
            })
        
        result = pd.DataFrame(correlations)
        result = result.sort_values('abs_correlation', ascending=False)
        
        return result
    
    def analyze_redundancy(self, data: pd.DataFrame,
                          features: List[str],
                          threshold: float = 0.9) -> Dict:
        """
        Find redundant features (highly correlated with each other).
        
        Args:
            data: DataFrame with features
            features: List of features
            threshold: Correlation threshold for redundancy
            
        Returns:
            Dictionary with redundant feature pairs
        """
        # Calculate correlation matrix
        corr_matrix = data[features].corr()
        
        # Find highly correlated pairs
        redundant_pairs = []
        
        for i in range(len(features)):
            for j in range(i+1, len(features)):
                corr = abs(corr_matrix.iloc[i, j])
                
                if corr > threshold:
                    redundant_pairs.append({
                        'feature1': features[i],
                        'feature2': features[j],
                        'correlation': corr
                    })
        
        return {
            'redundant_pairs': redundant_pairs,
            'num_redundant': len(redundant_pairs)
        }
