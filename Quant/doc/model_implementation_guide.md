# Model Implementation Guide

## Table of Contents
1. [Introduction](#introduction)
2. [Model Type Overview](#model-type-overview)
3. [Implementation Requirements](#implementation-requirements)
4. [Step-by-Step Implementation](#step-by-step-implementation)
5. [Example Implementations](#example-implementations)
6. [Testing Your Model](#testing-your-model)
7. [Advanced Patterns](#advanced-patterns)
8. [Common Pitfalls](#common-pitfalls)

---

## 1. Introduction

This guide shows you how to implement custom trading models that integrate seamlessly with the quantitative trading framework. All models inherit from one of three base classes and must implement specific methods to ensure compatibility.

### Three Model Types

1. **Base Models** - Make buy/sell/hold predictions from market data
2. **Auxiliary Models** - Predict market conditions (volatility, regime, etc.)
3. **Meta Models** - Combine predictions from other models

---

## 2. Model Type Overview

### Base Models

**Purpose:** Generate trading signals from financial data and optional auxiliary predictions.

**Input:** 
- OHLCV data + technical indicators
- Optional: Auxiliary model predictions (volatility, regime)

**Output:**
- `signal`: -1 (sell), 0 (hold), 1 (buy) per ticker
- `confidence`: 0.0 to 1.0 per ticker

**Categories:**
- **Trend Following**: MACD, Moving Average Crossover, Breakout, Momentum
- **Mean Reversion**: RSI, Bollinger Bands, Pairs Trading, Z-Score

### Auxiliary Models

**Purpose:** Predict market conditions to help other models.

**Input:**
- OHLCV data + technical indicators

**Output:**
- Continuous values (e.g., volatility forecast)
- Categorical values (e.g., bull/bear/sideways regime)

**Types:**
- Volatility forecasting (GARCH, EWMA)
- Regime detection (HMM, clustering)
- Sentiment analysis
- Correlation estimation

### Meta Models

**Purpose:** Aggregate predictions from multiple models.

**Input:**
- Historical predictions from dependency models
- Current predictions at decision time
- Optional: Market data

**Output:**
- `signal`: -1, 0, 1 per ticker
- `confidence`: 0.0 to 1.0 per ticker

**Methods:**
- Simple/weighted voting
- Stacking (ML on top of predictions)
- Reinforcement learning
- Dynamic model selection

---

## 3. Implementation Requirements

### All Models Must:

1. **Inherit from appropriate base class**
   - `BaseModel` for trading models
   - `AuxiliaryModel` for auxiliary predictions
   - `MetaModel` for meta-learning

2. **Implement required methods**
   - `_train_implementation()`
   - `_predict_implementation()`
   - `get_hyperparameter_space()`
   - `_get_model_state()`
   - `_set_model_state()`

3. **Accept standard data format**
   - MultiIndex DataFrame: (date, ticker)
   - Columns: OHLCV + requested features

4. **Return standard output format**
   - DataFrame indexed by ticker
   - Columns: `['signal', 'confidence']` for Base/Meta
   - Varies for Auxiliary models

5. **Handle multiple stocks in parallel**
   - Use vectorized operations
   - GroupBy ticker for per-stock calculations

6. **Track training windows**
   - Automatically handled by base class
   - Just implement the logic

---

## 4. Step-by-Step Implementation

### Step 1: Choose Model Type and Create File

Create a new file in the appropriate directory:

```
models/
├── trend/              # Trend-following base models
│   ├── __init__.py
│   ├── macd.py
│   ├── moving_average.py
│   └── breakout.py
├── mean_reversion/     # Mean-reversion base models
│   ├── __init__.py
│   ├── rsi.py
│   ├── bollinger.py
│   └── zscore.py
├── auxiliary/          # Auxiliary models
│   ├── __init__.py
│   ├── volatility.py
│   ├── regime.py
│   └── sentiment.py
└── meta/               # Meta models
    ├── __init__.py
    ├── ensemble.py
    └── stacking.py
```

### Step 2: Import Required Classes

```python
import numpy as np
import pandas as pd
from typing import Dict, Optional
from datetime import datetime

from models.base import BaseModel, ModelConfig
# or: from models.base import AuxiliaryModel, ModelConfig
# or: from models.base import MetaModel, ModelConfig
```

### Step 3: Define Model Class

```python
class MyCustomModel(BaseModel):
    """
    Brief description of what your model does.
    
    This model uses [strategy description] to generate trading signals.
    It works best in [market conditions].
    """
    
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        
        # Set model category
        self.model_category = 'trend_following'  # or 'mean_reversion'
        
        # Initialize model-specific attributes
        self.parameter1 = config.parameters.get('parameter1', default_value)
        self.parameter2 = config.parameters.get('parameter2', default_value)
        
        # Store learned parameters (set during training)
        self.learned_weights = None
        self.scaler = None
```

### Step 4: Implement Training Logic

```python
    def _train_implementation(self, data: pd.DataFrame, 
                            start_date: datetime, end_date: datetime) -> None:
        """
        Train the model on provided data.
        
        Args:
            data: MultiIndex DataFrame (date, ticker) with features
            start_date: Start of training window
            end_date: End of training window
        """
        # Filter to training window
        train_data = data.loc[
            (data.index.get_level_values(0) >= start_date) & 
            (data.index.get_level_values(0) <= end_date)
        ]
        
        # Extract features and labels
        features = self._extract_features(train_data)
        labels = self._create_labels(train_data)
        
        # Train your model
        # This varies greatly by model type
        
        # Example: Simple threshold-based model
        self.learned_weights = self._calculate_optimal_weights(features, labels)
        
        # Example: ML model
        # from sklearn.ensemble import RandomForestClassifier
        # self.model = RandomForestClassifier(**self.config.parameters)
        # self.model.fit(features, labels)
        
        # Store any necessary state
        self.scaler = self._fit_scaler(features)
        
        self.logger.info(f"Training completed for {self.name}")
```

### Step 5: Implement Prediction Logic

```python
    def _predict_implementation(self, data: pd.DataFrame, 
                               date: datetime) -> pd.DataFrame:
        """
        Make predictions for given date.
        
        Args:
            data: MultiIndex DataFrame with sufficient history
            date: Date to make prediction for
        
        Returns:
            DataFrame with columns ['signal', 'confidence'] indexed by ticker
        """
        # Get data up to prediction date (not including it)
        historical_data = data.loc[
            data.index.get_level_values(0) < date
        ]
        
        # Get tickers for this date
        tickers = data.loc[date].index if date in data.index.get_level_values(0) else []
        
        if len(tickers) == 0:
            return pd.DataFrame(columns=['signal', 'confidence'])
        
        # Calculate features for each ticker
        features = self._extract_features(historical_data)
        
        # Make predictions (vectorized across all tickers)
        signals, confidences = self._generate_signals(features, tickers, date)
        
        # Create output DataFrame
        result = pd.DataFrame({
            'signal': signals,
            'confidence': confidences
        }, index=tickers)
        
        # Ensure signals are in {-1, 0, 1}
        result['signal'] = result['signal'].clip(-1, 1).astype(int)
        
        # Ensure confidences are in [0, 1]
        result['confidence'] = result['confidence'].clip(0, 1)
        
        return result
```

### Step 6: Define Hyperparameter Space

```python
    def get_hyperparameter_space(self) -> Dict:
        """
        Define hyperparameter search space for optimization.
        
        Returns:
            Dict with hyperparameter definitions
        """
        return {
            'parameter1': {
                'type': 'int',
                'range': [10, 50],
                'default': 20,
                'description': 'Description of parameter1'
            },
            'parameter2': {
                'type': 'float',
                'range': [0.01, 0.1],
                'default': 0.05,
                'description': 'Description of parameter2'
            },
            'parameter3': {
                'type': 'categorical',
                'values': ['option1', 'option2', 'option3'],
                'default': 'option1',
                'description': 'Description of parameter3'
            }
        }
```

### Step 7: Implement State Management

```python
    def _get_model_state(self) -> Dict:
        """
        Get model state for serialization.
        
        Returns:
            Dict containing all model state
        """
        return {
            'learned_weights': self.learned_weights,
            'scaler': self.scaler,
            'parameter1': self.parameter1,
            'parameter2': self.parameter2
            # Add any other learned parameters
        }
    
    def _set_model_state(self, state: Dict) -> None:
        """
        Set model state from serialization.
        
        Args:
            state: Dict containing model state
        """
        self.learned_weights = state.get('learned_weights')
        self.scaler = state.get('scaler')
        self.parameter1 = state.get('parameter1', self.parameter1)
        self.parameter2 = state.get('parameter2', self.parameter2)
```

### Step 8: Add Helper Methods

```python
    def _extract_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Extract and prepare features for model."""
        # Your feature extraction logic
        pass
    
    def _create_labels(self, data: pd.DataFrame) -> pd.Series:
        """Create training labels from data."""
        # Example: Next day returns
        returns = data.groupby(level='ticker')['close'].pct_change(1).shift(-1)
        
        # Convert to signals: 1 if return > threshold, -1 if < -threshold, 0 otherwise
        threshold = 0.01
        labels = pd.Series(0, index=returns.index)
        labels[returns > threshold] = 1
        labels[returns < -threshold] = -1
        
        return labels
    
    def _generate_signals(self, features: pd.DataFrame, 
                         tickers: list, date: datetime) -> tuple:
        """Generate signals and confidences from features."""
        # Your signal generation logic
        pass
```

---

## 5. Example Implementations

### Example 1: MACD Trend Following Model

```python
"""
MACD Trend Following Model
==========================

Uses MACD (Moving Average Convergence Divergence) to identify trends.
Generates buy signals when MACD crosses above signal line,
sell signals when MACD crosses below signal line.
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple
from datetime import datetime

from models.base import BaseModel, ModelConfig


class MACDModel(BaseModel):
    """MACD-based trend following model."""
    
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        
        # Set model category
        self.model_category = 'trend_following'
        
        # Extract parameters
        self.short_period = config.parameters.get('short_period', 12)
        self.long_period = config.parameters.get('long_period', 26)
        self.signal_period = config.parameters.get('signal_period', 9)
        self.threshold = config.parameters.get('threshold', 0.02)
        
        # Learned parameters (could be adaptive thresholds)
        self.adaptive_threshold = None
        self.historical_volatility = None
    
    def _train_implementation(self, data: pd.DataFrame, 
                            start_date: datetime, end_date: datetime) -> None:
        """
        Train MACD model - calculate adaptive thresholds based on volatility.
        """
        # Filter to training window
        train_data = data.loc[
            (data.index.get_level_values(0) >= start_date) & 
            (data.index.get_level_values(0) <= end_date)
        ]
        
        # Calculate historical volatility per ticker
        self.historical_volatility = train_data.groupby(level='ticker')['close'].apply(
            lambda x: x.pct_change().std()
        ).to_dict()
        
        # Calculate MACD values
        macd_data = self._calculate_macd(train_data)
        
        # Calculate adaptive threshold based on MACD histogram distribution
        histogram = macd_data.groupby(level='ticker')['macd_histogram'].apply(
            lambda x: x.std()
        )
        
        # Adaptive threshold is percentage of histogram std
        self.adaptive_threshold = (histogram * self.threshold).to_dict()
        
        self.logger.info(
            f"MACD model trained with short={self.short_period}, "
            f"long={self.long_period}, signal={self.signal_period}"
        )
    
    def _predict_implementation(self, data: pd.DataFrame, 
                               date: datetime) -> pd.DataFrame:
        """
        Generate MACD-based trading signals.
        """
        # Get recent data for MACD calculation
        lookback_date = date - pd.Timedelta(days=self.lookback_history)
        recent_data = data.loc[
            (data.index.get_level_values(0) >= lookback_date) & 
            (data.index.get_level_values(0) < date)
        ]
        
        # Get tickers available on prediction date
        if date not in data.index.get_level_values(0):
            return pd.DataFrame(columns=['signal', 'confidence'])
        
        tickers = data.loc[date].index.tolist()
        
        # Calculate MACD for each ticker
        macd_data = self._calculate_macd(recent_data)
        
        # Get latest MACD values (most recent date before prediction)
        latest_date = macd_data.index.get_level_values(0).max()
        latest_macd = macd_data.loc[latest_date]
        
        # Generate signals
        signals = []
        confidences = []
        
        for ticker in tickers:
            if ticker not in latest_macd.index:
                signals.append(0)
                confidences.append(0.0)
                continue
            
            macd = latest_macd.loc[ticker, 'macd']
            signal_line = latest_macd.loc[ticker, 'signal_line']
            histogram = latest_macd.loc[ticker, 'macd_histogram']
            
            # Get adaptive threshold for this ticker
            threshold = self.adaptive_threshold.get(ticker, self.threshold)
            
            # Generate signal based on MACD crossover
            if histogram > threshold:
                # MACD above signal line - bullish
                signal = 1
                confidence = min(abs(histogram) / (threshold * 3), 1.0)
            elif histogram < -threshold:
                # MACD below signal line - bearish
                signal = -1
                confidence = min(abs(histogram) / (threshold * 3), 1.0)
            else:
                # No clear signal
                signal = 0
                confidence = 0.0
            
            signals.append(signal)
            confidences.append(confidence)
        
        # Create result DataFrame
        result = pd.DataFrame({
            'signal': signals,
            'confidence': confidences
        }, index=tickers)
        
        return result
    
    def _calculate_macd(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate MACD indicator for all tickers.
        
        Returns DataFrame with MACD, signal line, and histogram.
        """
        result_list = []
        
        for ticker, group in data.groupby(level='ticker'):
            # Sort by date
            group = group.sort_index(level='date')
            prices = group['close']
            
            # Calculate EMAs
            ema_short = prices.ewm(span=self.short_period, adjust=False).mean()
            ema_long = prices.ewm(span=self.long_period, adjust=False).mean()
            
            # Calculate MACD
            macd = ema_short - ema_long
            
            # Calculate signal line
            signal_line = macd.ewm(span=self.signal_period, adjust=False).mean()
            
            # Calculate histogram
            histogram = macd - signal_line
            
            # Create DataFrame
            ticker_result = pd.DataFrame({
                'macd': macd,
                'signal_line': signal_line,
                'macd_histogram': histogram
            })
            
            result_list.append(ticker_result)
        
        result = pd.concat(result_list)
        return result
    
    def get_hyperparameter_space(self) -> Dict:
        """Define hyperparameter search space."""
        return {
            'short_period': {
                'type': 'categorical',
                'values': [8, 10, 12, 15],
                'default': 12,
                'description': 'Fast EMA period'
            },
            'long_period': {
                'type': 'int',
                'range': [20, 40],
                'step': 2,
                'default': 26,
                'description': 'Slow EMA period'
            },
            'signal_period': {
                'type': 'int',
                'range': [7, 12],
                'default': 9,
                'description': 'Signal line period'
            },
            'threshold': {
                'type': 'float',
                'range': [0.001, 0.05],
                'step': 0.001,
                'default': 0.02,
                'description': 'Signal threshold'
            }
        }
    
    def _get_model_state(self) -> Dict:
        """Get model state for serialization."""
        return {
            'short_period': self.short_period,
            'long_period': self.long_period,
            'signal_period': self.signal_period,
            'threshold': self.threshold,
            'adaptive_threshold': self.adaptive_threshold,
            'historical_volatility': self.historical_volatility
        }
    
    def _set_model_state(self, state: Dict) -> None:
        """Set model state from serialization."""
        self.short_period = state.get('short_period', 12)
        self.long_period = state.get('long_period', 26)
        self.signal_period = state.get('signal_period', 9)
        self.threshold = state.get('threshold', 0.02)
        self.adaptive_threshold = state.get('adaptive_threshold')
        self.historical_volatility = state.get('historical_volatility')
```

### Example 2: RSI Mean Reversion Model

```python
"""
RSI Mean Reversion Model
=========================

Uses RSI (Relative Strength Index) to identify overbought/oversold conditions.
Generates buy signals when RSI is oversold (< 30),
sell signals when RSI is overbought (> 70).
"""

import numpy as np
import pandas as pd
from typing import Dict
from datetime import datetime

from models.base import BaseModel, ModelConfig


class RSIModel(BaseModel):
    """RSI-based mean reversion model."""
    
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        
        # Set model category
        self.model_category = 'mean_reversion'
        
        # Extract parameters
        self.period = config.parameters.get('period', 14)
        self.oversold = config.parameters.get('oversold', 30)
        self.overbought = config.parameters.get('overbought', 70)
        self.use_dynamic_thresholds = config.parameters.get('use_dynamic_thresholds', False)
        
        # Learned dynamic thresholds
        self.dynamic_oversold = None
        self.dynamic_overbought = None
    
    def _train_implementation(self, data: pd.DataFrame, 
                            start_date: datetime, end_date: datetime) -> None:
        """
        Train RSI model - calculate dynamic thresholds if enabled.
        """
        train_data = data.loc[
            (data.index.get_level_values(0) >= start_date) & 
            (data.index.get_level_values(0) <= end_date)
        ]
        
        if self.use_dynamic_thresholds:
            # Calculate RSI for training data
            rsi_data = self._calculate_rsi(train_data)
            
            # Calculate dynamic thresholds based on percentiles
            # 20th percentile for oversold, 80th for overbought
            self.dynamic_oversold = rsi_data.groupby(level='ticker')['rsi'].apply(
                lambda x: x.quantile(0.2)
            ).to_dict()
            
            self.dynamic_overbought = rsi_data.groupby(level='ticker')['rsi'].apply(
                lambda x: x.quantile(0.8)
            ).to_dict()
            
            self.logger.info("Dynamic RSI thresholds calculated")
        else:
            self.logger.info(f"Using static RSI thresholds: {self.oversold}/{self.overbought}")
    
    def _predict_implementation(self, data: pd.DataFrame, 
                               date: datetime) -> pd.DataFrame:
        """
        Generate RSI-based mean reversion signals.
        """
        # Get recent data
        lookback_date = date - pd.Timedelta(days=self.lookback_history)
        recent_data = data.loc[
            (data.index.get_level_values(0) >= lookback_date) & 
            (data.index.get_level_values(0) < date)
        ]
        
        if date not in data.index.get_level_values(0):
            return pd.DataFrame(columns=['signal', 'confidence'])
        
        tickers = data.loc[date].index.tolist()
        
        # Calculate RSI
        rsi_data = self._calculate_rsi(recent_data)
        
        # Get latest RSI values
        latest_date = rsi_data.index.get_level_values(0).max()
        latest_rsi = rsi_data.loc[latest_date]
        
        # Generate signals
        signals = []
        confidences = []
        
        for ticker in tickers:
            if ticker not in latest_rsi.index:
                signals.append(0)
                confidences.append(0.0)
                continue
            
            rsi = latest_rsi.loc[ticker, 'rsi']
            
            # Get thresholds (dynamic or static)
            if self.use_dynamic_thresholds:
                oversold_threshold = self.dynamic_oversold.get(ticker, self.oversold)
                overbought_threshold = self.dynamic_overbought.get(ticker, self.overbought)
            else:
                oversold_threshold = self.oversold
                overbought_threshold = self.overbought
            
            # Generate signal
            if rsi < oversold_threshold:
                # Oversold - buy signal
                signal = 1
                # Confidence increases as RSI gets more oversold
                confidence = min((oversold_threshold - rsi) / oversold_threshold, 1.0)
            elif rsi > overbought_threshold:
                # Overbought - sell signal
                signal = -1
                # Confidence increases as RSI gets more overbought
                confidence = min((rsi - overbought_threshold) / (100 - overbought_threshold), 1.0)
            else:
                # Neutral zone
                signal = 0
                confidence = 0.0
            
            signals.append(signal)
            confidences.append(confidence)
        
        result = pd.DataFrame({
            'signal': signals,
            'confidence': confidences
        }, index=tickers)
        
        return result
    
    def _calculate_rsi(self, data: pd.DataFrame) -> pd.DataFrame:
        """Calculate RSI indicator for all tickers."""
        result_list = []
        
        for ticker, group in data.groupby(level='ticker'):
            group = group.sort_index(level='date')
            prices = group['close']
            
            # Calculate price changes
            delta = prices.diff()
            
            # Separate gains and losses
            gains = delta.where(delta > 0, 0)
            losses = -delta.where(delta < 0, 0)
            
            # Calculate average gains and losses
            avg_gains = gains.rolling(window=self.period).mean()
            avg_losses = losses.rolling(window=self.period).mean()
            
            # Calculate RS and RSI
            rs = avg_gains / avg_losses
            rsi = 100 - (100 / (1 + rs))
            
            ticker_result = pd.DataFrame({
                'rsi': rsi
            })
            
            result_list.append(ticker_result)
        
        result = pd.concat(result_list)
        return result
    
    def get_hyperparameter_space(self) -> Dict:
        """Define hyperparameter search space."""
        return {
            'period': {
                'type': 'int',
                'range': [10, 20],
                'default': 14,
                'description': 'RSI calculation period'
            },
            'oversold': {
                'type': 'int',
                'range': [20, 40],
                'default': 30,
                'description': 'Oversold threshold'
            },
            'overbought': {
                'type': 'int',
                'range': [60, 80],
                'default': 70,
                'description': 'Overbought threshold'
            },
            'use_dynamic_thresholds': {
                'type': 'categorical',
                'values': [True, False],
                'default': False,
                'description': 'Use dynamic or static thresholds'
            }
        }
    
    def _get_model_state(self) -> Dict:
        """Get model state."""
        return {
            'period': self.period,
            'oversold': self.oversold,
            'overbought': self.overbought,
            'use_dynamic_thresholds': self.use_dynamic_thresholds,
            'dynamic_oversold': self.dynamic_oversold,
            'dynamic_overbought': self.dynamic_overbought
        }
    
    def _set_model_state(self, state: Dict) -> None:
        """Set model state."""
        self.period = state.get('period', 14)
        self.oversold = state.get('oversold', 30)
        self.overbought = state.get('overbought', 70)
        self.use_dynamic_thresholds = state.get('use_dynamic_thresholds', False)
        self.dynamic_oversold = state.get('dynamic_oversold')
        self.dynamic_overbought = state.get('dynamic_overbought')
```

### Example 3: GARCH Volatility Auxiliary Model

```python
"""
GARCH Volatility Auxiliary Model
================================

Predicts future volatility using GARCH(1,1) model.
This is an auxiliary model that other models can use.
"""

import numpy as np
import pandas as pd
from typing import Dict
from datetime import datetime

from models.base import AuxiliaryModel, ModelConfig


class GARCHVolatilityModel(AuxiliaryModel):
    """GARCH-based volatility forecasting model."""
    
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        
        # Set prediction type
        self.prediction_type = 'continuous'
        
        # GARCH parameters
        self.p = config.parameters.get('p', 1)
        self.q = config.parameters.get('q', 1)
        self.distribution = config.parameters.get('distribution', 'normal')
        
        # Learned GARCH parameters per ticker
        self.garch_params = {}
    
    def _train_implementation(self, data: pd.DataFrame, 
                            start_date: datetime, end_date: datetime) -> None:
        """
        Train GARCH model for each ticker.
        """
        from arch import arch_model  # GARCH implementation
        
        train_data = data.loc[
            (data.index.get_level_values(0) >= start_date) & 
            (data.index.get_level_values(0) <= end_date)
        ]
        
        # Fit GARCH model for each ticker
        for ticker, group in train_data.groupby(level='ticker'):
            try:
                # Calculate returns
                group = group.sort_index(level='date')
                returns = group['close'].pct_change().dropna() * 100  # GARCH expects %
                
                # Fit GARCH model
                model = arch_model(
                    returns,
                    vol='Garch',
                    p=self.p,
                    q=self.q,
                    dist=self.distribution
                )
                
                result = model.fit(disp='off')
                
                # Store parameters
                self.garch_params[ticker] = {
                    'omega': result.params['omega'],
                    'alpha': result.params[f'alpha[{self.p}]'],
                    'beta': result.params[f'beta[{self.q}]'],
                    'model': result
                }
                
            except Exception as e:
                self.logger.warning(f"Failed to fit GARCH for {ticker}: {e}")
                # Use simple volatility as fallback
                self.garch_params[ticker] = {
                    'simple_vol': returns.std()
                }
        
        self.logger.info(f"GARCH models trained for {len(self.garch_params)} tickers")
    
    def _predict_implementation(self, data: pd.DataFrame, 
                               date: datetime) -> pd.DataFrame:
        """
        Predict volatility for next period.
        """
        lookback_date = date - pd.Timedelta(days=self.lookback_history)
        recent_data = data.loc[
            (data.index.get_level_values(0) >= lookback_date) & 
            (data.index.get_level_values(0) < date)
        ]
        
        if date not in data.index.get_level_values(0):
            return pd.DataFrame(columns=['volatility'])
        
        tickers = data.loc[date].index.tolist()
        
        # Predict volatility for each ticker
        volatility_predictions = []
        
        for ticker in tickers:
            if ticker not in self.garch_params:
                volatility_predictions.append(np.nan)
                continue
            
            params = self.garch_params[ticker]
            
            if 'simple_vol' in params:
                # Fallback to simple volatility
                volatility_predictions.append(params['simple_vol'])
            else:
                # Use GARCH forecast
                ticker_data = recent_data.loc[
                    recent_data.index.get_level_values('ticker') == ticker
                ]
                returns = ticker_data['close'].pct_change().dropna() * 100
                
                # Forecast next period
                forecast = params['model'].forecast(horizon=1)
                predicted_variance = forecast.variance.values[-1, 0]
                predicted_volatility = np.sqrt(predicted_variance)
                
                volatility_predictions.append(predicted_volatility)
        
        # Create result DataFrame
        result = pd.DataFrame({
            'volatility': volatility_predictions
        }, index=tickers)
        
        return result
    
    def get_hyperparameter_space(self) -> Dict:
        """Define hyperparameter search space."""
        return {
            'p': {
                'type': 'int',
                'range': [1, 3],
                'default': 1,
                'description': 'GARCH lag order'
            },
            'q': {
                'type': 'int',
                'range': [1, 3],
                'default': 1,
                'description': 'ARCH lag order'
            },
            'distribution': {
                'type': 'categorical',
                'values': ['normal', 't', 'skewt'],
                'default': 'normal',
                'description': 'Error distribution'
            }
        }
    
    def _get_model_state(self) -> Dict:
        """Get model state."""
        return {
            'p': self.p,
            'q': self.q,
            'distribution': self.distribution,
            'garch_params': self.garch_params
        }
    
    def _set_model_state(self, state: Dict) -> None:
        """Set model state."""
        self.p = state.get('p', 1)
        self.q = state.get('q', 1)
        self.distribution = state.get('distribution', 'normal')
        self.garch_params = state.get('garch_params', {})
```

### Example 4: Ensemble Meta Model

```python
"""
Ensemble Meta Model
===================

Combines predictions from multiple base models using weighted voting.
Learns optimal weights during training based on historical performance.
"""

import numpy as np
import pandas as pd
from typing import Dict, List
from datetime import datetime
from scipy.optimize import minimize

from models.base import MetaModel, ModelConfig


class EnsembleMetaModel(MetaModel):
    """Weighted ensemble of multiple models."""
    
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        
        # Get model dependencies
        self.required_predictions = config.parameters.get('dependency_models', [])
        
        # Aggregation method
        self.aggregation_method = config.parameters.get(
            'aggregation_method', 'weighted_vote'
        )
        
        # Learned weights for each model
        self.model_weights = None
        
        # Performance tracking
        self.model_performance = {}
    
    def _train_implementation(self, data: pd.DataFrame, 
                            start_date: datetime, end_date: datetime,
                            predictions: Dict[str, pd.DataFrame]) -> None:
        """
        Train meta model by learning optimal weights.
        
        Args:
            data: Market data
            start_date: Training start
            end_date: Training end
            predictions: Historical predictions from dependency models
        """
        # Extract actual returns for evaluation
        train_data = data.loc[
            (data.index.get_level_values(0) >= start_date) & 
            (data.index.get_level_values(0) <= end_date)
        ]
        
        # Calculate forward returns (actual outcomes)
        actual_returns = self._calculate_forward_returns(train_data)
        
        # Evaluate each model's historical performance
        model_scores = {}
        
        for model_name in self.required_predictions:
            if model_name not in predictions:
                continue
            
            model_preds = predictions[model_name]
            
            # Calculate accuracy and profitability
            score = self._evaluate_model_predictions(
                model_preds, actual_returns
            )
            
            model_scores[model_name] = score
        
        if self.aggregation_method == 'weighted_vote':
            # Learn optimal weights
            self.model_weights = self._optimize_weights(
                predictions, actual_returns
            )
        elif self.aggregation_method == 'equal_weight':
            # Equal weights
            n_models = len(self.required_predictions)
            self.model_weights = {
                model: 1.0 / n_models 
                for model in self.required_predictions
            }
        elif self.aggregation_method == 'performance_weighted':
            # Weight by historical performance
            total_score = sum(model_scores.values())
            self.model_weights = {
                model: score / total_score
                for model, score in model_scores.items()
            }
        
        self.model_performance = model_scores
        
        self.logger.info(
            f"Meta model trained. Weights: {self.model_weights}"
        )
    
    def _predict_implementation(self, data: pd.DataFrame, date: datetime,
                               current_predictions: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Generate meta predictions by combining model predictions.
        """
        if date not in data.index.get_level_values(0):
            return pd.DataFrame(columns=['signal', 'confidence'])
        
        tickers = data.loc[date].index.tolist()
        
        # Collect predictions from all models
        all_signals = {}
        all_confidences = {}
        
        for model_name in self.required_predictions:
            if model_name not in current_predictions:
                self.logger.warning(f"Missing predictions from {model_name}")
                continue
            
            preds = current_predictions[model_name]
            
            # Ensure predictions are for current tickers
            common_tickers = [t for t in tickers if t in preds.index]
            
            all_signals[model_name] = preds.loc[common_tickers, 'signal']
            all_confidences[model_name] = preds.loc[common_tickers, 'confidence']
        
        # Aggregate predictions
        if self.aggregation_method in ['weighted_vote', 'equal_weight', 'performance_weighted']:
            final_signals, final_confidences = self._weighted_vote_aggregation(
                all_signals, all_confidences, tickers
            )
        else:
            raise ValueError(f"Unknown aggregation method: {self.aggregation_method}")
        
        result = pd.DataFrame({
            'signal': final_signals,
            'confidence': final_confidences
        }, index=tickers)
        
        return result
    
    def _weighted_vote_aggregation(self, all_signals: Dict, 
                                   all_confidences: Dict,
                                   tickers: List[str]) -> tuple:
        """
        Aggregate using weighted voting.
        """
        final_signals = []
        final_confidences = []
        
        for ticker in tickers:
            # Weighted sum of signals
            weighted_signal = 0.0
            total_weight = 0.0
            
            for model_name, signals in all_signals.items():
                if ticker not in signals.index:
                    continue
                
                weight = self.model_weights.get(model_name, 0.0)
                signal = signals.loc[ticker]
                confidence = all_confidences[model_name].loc[ticker]
                
                # Weight by both model weight and prediction confidence
                effective_weight = weight * confidence
                
                weighted_signal += signal * effective_weight
                total_weight += effective_weight
            
            if total_weight > 0:
                # Normalize and round to {-1, 0, 1}
                avg_signal = weighted_signal / total_weight
                
                # Use threshold for final decision
                if avg_signal > 0.3:
                    final_signal = 1
                elif avg_signal < -0.3:
                    final_signal = -1
                else:
                    final_signal = 0
                
                # Confidence is based on agreement strength
                final_confidence = min(abs(avg_signal), 1.0)
            else:
                final_signal = 0
                final_confidence = 0.0
            
            final_signals.append(final_signal)
            final_confidences.append(final_confidence)
        
        return final_signals, final_confidences
    
    def _calculate_forward_returns(self, data: pd.DataFrame) -> pd.DataFrame:
        """Calculate forward returns for evaluation."""
        returns = data.groupby(level='ticker')['close'].pct_change(1).shift(-1)
        return returns
    
    def _evaluate_model_predictions(self, predictions: pd.DataFrame,
                                    actual_returns: pd.Series) -> float:
        """
        Evaluate model predictions against actual returns.
        Returns a performance score.
        """
        # Align predictions with returns
        aligned_preds = predictions.loc[
            predictions.index.isin(actual_returns.index)
        ]
        aligned_returns = actual_returns.loc[aligned_preds.index]
        
        # Calculate directional accuracy
        pred_direction = np.sign(aligned_preds['signal'])
        actual_direction = np.sign(aligned_returns)
        
        accuracy = (pred_direction == actual_direction).mean()
        
        # Calculate average return when following signals
        signal_returns = aligned_returns * aligned_preds['signal']
        avg_return = signal_returns[aligned_preds['signal'] != 0].mean()
        
        # Combine metrics
        score = accuracy * (1 + avg_return)
        
        return score
    
    def _optimize_weights(self, predictions: Dict[str, pd.DataFrame],
                         actual_returns: pd.Series) -> Dict[str, float]:
        """
        Optimize model weights using historical performance.
        """
        model_names = list(predictions.keys())
        n_models = len(model_names)
        
        def objective(weights):
            # Create weighted ensemble predictions
            combined_signal = np.zeros(len(actual_returns))
            
            for i, model_name in enumerate(model_names):
                preds = predictions[model_name]
                aligned_preds = preds.loc[
                    preds.index.isin(actual_returns.index)
                ]
                
                combined_signal += weights[i] * aligned_preds['signal'].values
            
            # Calculate returns from following ensemble
            ensemble_returns = actual_returns.values * np.sign(combined_signal)
            
            # Maximize Sharpe ratio
            mean_return = ensemble_returns.mean()
            std_return = ensemble_returns.std()
            
            sharpe = mean_return / (std_return + 1e-6)
            
            return -sharpe  # Minimize negative Sharpe
        
        # Constraints: weights sum to 1 and are non-negative
        constraints = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}
        ]
        bounds = [(0, 1) for _ in range(n_models)]
        
        # Initial guess: equal weights
        x0 = np.ones(n_models) / n_models
        
        # Optimize
        result = minimize(
            objective,
            x0,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints
        )
        
        # Convert to dictionary
        optimal_weights = {
            model_names[i]: result.x[i]
            for i in range(n_models)
        }
        
        return optimal_weights
    
    def get_hyperparameter_space(self) -> Dict:
        """Define hyperparameter search space."""
        return {
            'aggregation_method': {
                'type': 'categorical',
                'values': ['weighted_vote', 'equal_weight', 'performance_weighted'],
                'default': 'weighted_vote',
                'description': 'Method for combining predictions'
            }
        }
    
    def _get_model_state(self) -> Dict:
        """Get model state."""
        return {
            'aggregation_method': self.aggregation_method,
            'model_weights': self.model_weights,
            'model_performance': self.model_performance,
            'required_predictions': self.required_predictions
        }
    
    def _set_model_state(self, state: Dict) -> None:
        """Set model state."""
        self.aggregation_method = state.get('aggregation_method', 'weighted_vote')
        self.model_weights = state.get('model_weights')
        self.model_performance = state.get('model_performance', {})
        self.required_predictions = state.get('required_predictions', [])
```

---

## 6. Testing Your Model

### Unit Tests Template

Create `tests/test_my_custom_model.py`:

```python
"""
Unit tests for MyCustomModel
"""

import unittest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from models.my_custom_model import MyCustomModel
from models.base import ModelConfig


class TestMyCustomModel(unittest.TestCase):
    """Test suite for MyCustomModel."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Create test configuration
        self.config = ModelConfig(
            name='test_model',
            model_type='base',
            lookback_history=20,
            training_history=100,
            retrain_frequency=21,
            parameters={
                'parameter1': 20,
                'parameter2': 0.05
            }
        )
        
        # Create model instance
        self.model = MyCustomModel(self.config)
        
        # Create synthetic test data
        self.test_data = self._create_test_data()
    
    def _create_test_data(self) -> pd.DataFrame:
        """Create synthetic market data for testing."""
        dates = pd.date_range(start='2020-01-01', end='2021-12-31', freq='D')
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
                'volume': np.random.randint(1000000, 10000000, n_days)
            })
            
            data_list.append(df)
        
        # Combine and create MultiIndex
        combined = pd.concat(data_list, ignore_index=True)
        combined = combined.set_index(['date', 'ticker'])
        
        return combined
    
    def test_model_initialization(self):
        """Test model initializes correctly."""
        self.assertEqual(self.model.name, 'test_model')
        self.assertEqual(self.model.lookback_history, 20)
        self.assertFalse(self.model.is_trained)
    
    def test_training(self):
        """Test model training."""
        train_start = datetime(2020, 1, 1)
        train_end = datetime(2020, 12, 31)
        
        # Train model
        self.model.train(self.test_data, train_start, train_end)
        
        # Check training state
        self.assertTrue(self.model.is_trained)
        self.assertEqual(self.model.training_window_start, train_start)
        self.assertEqual(self.model.training_window_end, train_end)
    
    def test_prediction_output_format(self):
        """Test prediction returns correct format."""
        # Train first
        self.model.train(
            self.test_data,
            datetime(2020, 1, 1),
            datetime(2020, 12, 31)
        )
        
        # Make prediction
        pred_date = datetime(2021, 1, 15)
        predictions = self.model.predict(self.test_data, pred_date)
        
        # Check format
        self.assertIsInstance(predictions, pd.DataFrame)
        self.assertIn('signal', predictions.columns)
        self.assertIn('confidence', predictions.columns)
        
        # Check signal values are in {-1, 0, 1}
        valid_signals = predictions['signal'].isin([-1, 0, 1]).all()
        self.assertTrue(valid_signals)
        
        # Check confidence values are in [0, 1]
        valid_confidence = (
            (predictions['confidence'] >= 0) & 
            (predictions['confidence'] <= 1)
        ).all()
        self.assertTrue(valid_confidence)
    
    def test_prediction_without_training(self):
        """Test that prediction fails without training."""
        with self.assertRaises(ValueError):
            self.model.predict(
                self.test_data,
                datetime(2021, 1, 15),
                allow_retrain=False
            )
    
    def test_automatic_retraining(self):
        """Test automatic retraining when needed."""
        # Initial training
        self.model.train(
            self.test_data,
            datetime(2020, 1, 1),
            datetime(2020, 12, 31)
        )
        
        initial_train_end = self.model.training_window_end
        
        # Predict far in the future (should trigger retrain)
        future_date = datetime(2021, 6, 1)
        predictions = self.model.predict(
            self.test_data,
            future_date,
            allow_retrain=True
        )
        
        # Check retraining occurred
        self.assertGreater(
            self.model.training_window_end,
            initial_train_end
        )
    
    def test_state_persistence(self):
        """Test model state can be saved and loaded."""
        import tempfile
        
        # Train model
        self.model.train(
            self.test_data,
            datetime(2020, 1, 1),
            datetime(2020, 12, 31)
        )
        
        # Make prediction
        pred1 = self.model.predict(self.test_data, datetime(2021, 1, 15))
        
        # Save state
        with tempfile.NamedTemporaryFile(delete=False) as f:
            temp_path = f.name
        
        self.model.save_state(temp_path)
        
        # Create new model and load state
        new_model = MyCustomModel(self.config)
        new_model.load_state(temp_path)
        
        # Make same prediction
        pred2 = new_model.predict(self.test_data, datetime(2021, 1, 15))
        
        # Check predictions are identical
        pd.testing.assert_frame_equal(pred1, pred2)
    
    def test_hyperparameter_space(self):
        """Test hyperparameter space is properly defined."""
        hp_space = self.model.get_hyperparameter_space()
        
        self.assertIsInstance(hp_space, dict)
        self.assertGreater(len(hp_space), 0)
        
        # Check each parameter has required fields
        for param_name, param_config in hp_space.items():
            self.assertIn('type', param_config)
            self.assertIn('default', param_config)
    
    def test_multi_ticker_handling(self):
        """Test model handles multiple tickers correctly."""
        # Train
        self.model.train(
            self.test_data,
            datetime(2020, 1, 1),
            datetime(2020, 12, 31)
        )
        
        # Predict
        predictions = self.model.predict(
            self.test_data,
            datetime(2021, 1, 15)
        )
        
        # Check we have predictions for all tickers
        tickers = self.test_data.loc[datetime(2021, 1, 15)].index.tolist()
        self.assertEqual(len(predictions), len(tickers))
    
    def test_insufficient_data(self):
        """Test model handles insufficient data gracefully."""
        # Create minimal data
        short_data = self.test_data.loc[
            (self.test_data.index.get_level_values(0) >= datetime(2020, 1, 1)) &
            (self.test_data.index.get_level_values(0) <= datetime(2020, 1, 10))
        ]
        
        # Try to train (should fail)
        with self.assertRaises(ValueError):
            self.model.train(
                short_data,
                datetime(2020, 1, 1),
                datetime(2020, 1, 10)
            )


if __name__ == '__main__':
    unittest.main()
```

### Integration Test

```python
"""
Integration test: Model → Backtest workflow
"""

import unittest
from datetime import datetime

from models.my_custom_model import MyCustomModel
from models.base import ModelConfig
from data.data_module import DataModule
from backtest.backtester import Backtester


class TestModelBacktestIntegration(unittest.TestCase):
    """Test model works end-to-end with backtest."""
    
    def test_full_workflow(self):
        """Test complete workflow from data → model → backtest."""
        # 1. Load data
        data_config = {
            'source': 'yfinance',
            'cache_dir': 'tests/cache'
        }
        data_module = DataModule(data_config)
        
        data = data_module.fetch(
            tickers=['AAPL', 'GOOGL', 'MSFT'],
            start_date=datetime(2020, 1, 1),
            end_date=datetime(2021, 12, 31),
            features=['close', 'volume', 'SMA_20', 'RSI_14']
        )
        
        # 2. Create and train model
        config = ModelConfig(
            name='test_model',
            model_type='base',
            lookback_history=20,
            training_history=100,
            retrain_frequency=21,
            parameters={'parameter1': 20}
        )
        
        model = MyCustomModel(config)
        model.train(
            data,
            datetime(2020, 1, 1),
            datetime(2020, 12, 31)
        )
        
        # 3. Run backtest
        backtest_config = {
            'initial_capital': 100000,
            'commission': 0.001,
            'slippage': 0.0005
        }
        
        backtester = Backtester(backtest_config)
        result = backtester.run(
            model,
            data,
            datetime(2021, 1, 1),
            datetime(2021, 12, 31)
        )
        
        # 4. Check results are valid
        metrics = result.get_metrics(['sharpe_ratio', 'total_return'])
        
        self.assertIn('sharpe_ratio', metrics)
        self.assertIn('total_return', metrics)
        self.assertIsInstance(metrics['sharpe_ratio'], float)
```

---

## 7. Advanced Patterns

### Pattern 1: Using Auxiliary Model Predictions

```python
def _predict_implementation(self, data: pd.DataFrame, 
                           date: datetime) -> pd.DataFrame:
    """Generate predictions using auxiliary model outputs."""
    
    # Check if auxiliary predictions are available
    if hasattr(self, 'auxiliary_predictions'):
        aux_preds = self.auxiliary_predictions.get(date)
        
        if aux_preds is not None:
            # Use volatility predictions to adjust confidence
            for ticker in tickers:
                vol = aux_preds.loc[ticker, 'volatility']
                
                # Lower confidence in high volatility
                if vol > threshold:
                    confidences[ticker] *= 0.5
    
    return result
```

### Pattern 2: Regime-Aware Trading

```python
def _predict_implementation(self, data: pd.DataFrame, 
                           date: datetime) -> pd.DataFrame:
    """Adjust strategy based on market regime."""
    
    # Get regime prediction
    regime = self._detect_regime(data, date)
    
    if regime == 'bull':
        # Aggressive in bull market
        threshold = 0.3
    elif regime == 'bear':
        # Defensive in bear market
        threshold = 0.7
        # Or don't trade at all
        return pd.DataFrame({
            'signal': 0,
            'confidence': 0.0
        }, index=tickers)
    else:
        # Normal thresholds in sideways
        threshold = 0.5
    
    # Generate signals with regime-adjusted thresholds
    ...
```

### Pattern 3: Portfolio-Aware Predictions

```python
def _predict_implementation(self, data: pd.DataFrame, 
                           date: datetime) -> pd.DataFrame:
    """Make predictions considering portfolio context."""
    
    # Get current portfolio state (if available)
    if hasattr(self, 'current_positions'):
        positions = self.current_positions
        
        # Adjust signals based on existing positions
        for ticker in tickers:
            if ticker in positions:
                position_size = positions[ticker]
                
                # Reduce confidence for adding to large positions
                if position_size > max_position:
                    confidences[ticker] *= 0.5
                
                # Consider mean reversion for existing positions
                if position_size > 0 and signals[ticker] == -1:
                    # Stronger sell signal to exit
                    confidences[ticker] *= 1.5
    
    return result
```

### Pattern 4: Multi-Timeframe Analysis

```python
def _extract_features(self, data: pd.DataFrame) -> pd.DataFrame:
    """Extract features across multiple timeframes."""
    
    features_list = []
    
    for ticker, group in data.groupby(level='ticker'):
        # Short-term (daily)
        short_ma = group['close'].rolling(window=10).mean()
        
        # Medium-term (weekly)
        medium_ma = group['close'].rolling(window=50).mean()
        
        # Long-term (monthly)
        long_ma = group['close'].rolling(window=200).mean()
        
        # Combine timeframes
        ticker_features = pd.DataFrame({
            'short_ma': short_ma,
            'medium_ma': medium_ma,
            'long_ma': long_ma,
            'short_trend': short_ma > medium_ma,
            'medium_trend': medium_ma > long_ma,
            'full_trend': short_ma > medium_ma and medium_ma > long_ma
        })
        
        features_list.append(ticker_features)
    
    return pd.concat(features_list)
```

### Pattern 5: Machine Learning Model Integration

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

class MLBasedModel(BaseModel):
    """ML-based trading model."""
    
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        
        # ML model
        self.ml_model = RandomForestClassifier(
            n_estimators=config.parameters.get('n_estimators', 100),
            max_depth=config.parameters.get('max_depth', 10),
            random_state=42
        )
        
        self.scaler = StandardScaler()
        self.feature_names = None
    
    def _train_implementation(self, data: pd.DataFrame, 
                            start_date: datetime, end_date: datetime) -> None:
        """Train ML model."""
        train_data = data.loc[
            (data.index.get_level_values(0) >= start_date) & 
            (data.index.get_level_values(0) <= end_date)
        ]
        
        # Extract features
        X = self._extract_ml_features(train_data)
        
        # Create labels: 1 if next day return > 0, -1 if < 0, 0 otherwise
        y = self._create_labels(train_data)
        
        # Remove NaN values
        mask = ~(X.isna().any(axis=1) | y.isna())
        X = X[mask]
        y = y[mask]
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Train model
        self.ml_model.fit(X_scaled, y)
        self.feature_names = X.columns.tolist()
        
        self.logger.info(f"ML model trained on {len(X)} samples")
    
    def _predict_implementation(self, data: pd.DataFrame, 
                               date: datetime) -> pd.DataFrame:
        """Generate ML-based predictions."""
        # Extract features for prediction
        lookback_date = date - pd.Timedelta(days=self.lookback_history)
        recent_data = data.loc[
            (data.index.get_level_values(0) >= lookback_date) & 
            (data.index.get_level_values(0) < date)
        ]
        
        if date not in data.index.get_level_values(0):
            return pd.DataFrame(columns=['signal', 'confidence'])
        
        tickers = data.loc[date].index.tolist()
        
        # Extract features for each ticker at prediction date
        X_pred = self._extract_ml_features_at_date(recent_data, date)
        
        # Scale features
        X_scaled = self.scaler.transform(X_pred)
        
        # Predict
        signals = self.ml_model.predict(X_scaled)
        
        # Get prediction probabilities for confidence
        probas = self.ml_model.predict_proba(X_scaled)
        confidences = probas.max(axis=1)  # Max probability
        
        result = pd.DataFrame({
            'signal': signals,
            'confidence': confidences
        }, index=tickers)
        
        return result
    
    def _extract_ml_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Extract features suitable for ML."""
        features_list = []
        
        for ticker, group in data.groupby(level='ticker'):
            # Technical indicators
            features = pd.DataFrame({
                'returns_1d': group['close'].pct_change(1),
                'returns_5d': group['close'].pct_change(5),
                'returns_20d': group['close'].pct_change(20),
                'volume_ratio': group['volume'] / group['volume'].rolling(20).mean(),
                'rsi': self._calculate_rsi(group['close'], 14),
                'macd_hist': self._calculate_macd_histogram(group['close']),
                'volatility': group['close'].pct_change().rolling(20).std(),
                'trend_strength': (group['close'] - group['close'].rolling(50).mean()) / group['close'].rolling(50).std(),
            })
            
            features_list.append(features)
        
        return pd.concat(features_list)
    
    def _extract_ml_features_at_date(self, data: pd.DataFrame, 
                                     date: datetime) -> pd.DataFrame:
        """Extract features for specific date."""
        # Get the most recent complete data point before date
        recent_date = data.index.get_level_values(0).max()
        
        all_features = self._extract_ml_features(data)
        
        if recent_date in all_features.index.get_level_values(0):
            return all_features.loc[recent_date][self.feature_names]
        else:
            return pd.DataFrame(columns=self.feature_names)
```

---

## 8. Common Pitfalls and Solutions

### Pitfall 1: Look-Ahead Bias

**Problem:** Using future data in predictions.

```python
# WRONG - Uses future data!
def _predict_implementation(self, data: pd.DataFrame, date: datetime):
    # This includes data from 'date' which hasn't happened yet
    recent_data = data.loc[data.index.get_level_values(0) <= date]
    
# CORRECT - Only uses past data
def _predict_implementation(self, data: pd.DataFrame, date: datetime):
    # Use strictly less than (<) not less than or equal (<=)
    recent_data = data.loc[data.index.get_level_values(0) < date]
```

### Pitfall 2: Not Handling Missing Data

**Problem:** Model crashes when some tickers have missing data.

```python
# WRONG - Assumes all data is present
def _predict_implementation(self, data: pd.DataFrame, date: datetime):
    latest_prices = data.loc[date, 'close']  # May fail
    
# CORRECT - Handle missing tickers gracefully
def _predict_implementation(self, data: pd.DataFrame, date: datetime):
    if date not in data.index.get_level_values(0):
        return pd.DataFrame(columns=['signal', 'confidence'])
    
    available_tickers = data.loc[date].index.tolist()
    
    for ticker in available_tickers:
        if ticker not in some_calculation:
            # Use default values
            signals.append(0)
            confidences.append(0.0)
```

### Pitfall 3: Not Vectorizing Operations

**Problem:** Slow performance with loops.

```python
# WRONG - Slow loop-based calculation
signals = []
for ticker in tickers:
    ticker_data = data.loc[data.index.get_level_values('ticker') == ticker]
    signal = calculate_signal(ticker_data)
    signals.append(signal)

# CORRECT - Vectorized calculation
signals = data.groupby(level='ticker').apply(lambda x: calculate_signal(x))
```

### Pitfall 4: Ignoring Training Window Requirements

**Problem:** Not providing enough historical data.

```python
# WRONG - Not checking data sufficiency
def train(self, data, start_date, end_date):
    # Directly use data without validation
    self._train_implementation(data, start_date, end_date)

# CORRECT - Validate data first (base class handles this)
def _train_implementation(self, data, start_date, end_date):
    # Base class already validated we have:
    # lookback_history + training_history days of data
    # Safe to proceed
```

### Pitfall 5: Not Normalizing Signals

**Problem:** Returning signals outside {-1, 0, 1}.

```python
# WRONG - Returns continuous values
def _predict_implementation(self, data, date):
    raw_scores = some_calculation()  # Returns values like 0.7, -0.3, etc.
    return pd.DataFrame({'signal': raw_scores, 'confidence': confidences})

# CORRECT - Convert to discrete signals
def _predict_implementation(self, data, date):
    raw_scores = some_calculation()
    
    # Convert to {-1, 0, 1}
    signals = np.zeros(len(raw_scores))
    signals[raw_scores > threshold] = 1
    signals[raw_scores < -threshold] = -1
    
    # Use absolute value for confidence
    confidences = np.abs(raw_scores).clip(0, 1)
    
    return pd.DataFrame({'signal': signals.astype(int), 'confidence': confidences})
```

### Pitfall 6: Not Handling State Properly

**Problem:** State not saved/loaded correctly.

```python
# WRONG - Incomplete state management
def _get_model_state(self):
    return {'some_param': self.some_param}
    # Missing learned parameters!

# CORRECT - Save all learned state
def _get_model_state(self):
    return {
        'some_param': self.some_param,
        'learned_weights': self.learned_weights,
        'scaler': self.scaler,
        'ml_model': self.ml_model,  # If using sklearn
        'feature_names': self.feature_names,
        # ALL learned parameters
    }
```

### Pitfall 7: Timezone Issues

**Problem:** Date comparisons fail due to timezone-aware vs naive datetimes.

```python
# WRONG - May cause timezone issues
train_data = data.loc[data.index.get_level_values(0) >= start_date]

# CORRECT - Ensure consistent timezone handling
def _ensure_timezone_consistent(self, data, date):
    data_dates = data.index.get_level_values(0)
    
    # Make both timezone-naive or both timezone-aware
    if hasattr(data_dates, 'tz') and data_dates.tz is not None:
        # Data is timezone-aware
        if date.tzinfo is None:
            date = date.replace(tzinfo=data_dates.tz)
    else:
        # Data is timezone-naive
        if date.tzinfo is not None:
            date = date.replace(tzinfo=None)
    
    return date
```

---

## 9. Complete Example: Bollinger Bands Model

Here's a complete, production-ready implementation:

```python
"""
Bollinger Bands Mean Reversion Model
====================================

Complete implementation with all best practices.
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple
from datetime import datetime, timedelta
import logging

from models.base import BaseModel, ModelConfig


class BollingerBandModel(BaseModel):
    """
    Bollinger Bands mean reversion strategy.
    
    Generates buy signals when price touches lower band (oversold),
    sell signals when price touches upper band (overbought).
    
    Features:
    - Dynamic band adjustment based on volatility
    - Confidence scoring based on distance from bands
    - Regime-aware trading (optional)
    """
    
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        
        # Model category
        self.model_category = 'mean_reversion'
        
        # Parameters
        self.period = config.parameters.get('period', 20)
        self.num_std = config.parameters.get('num_std', 2.0)
        self.use_dynamic_bands = config.parameters.get('use_dynamic_bands', False)
        self.min_confidence = config.parameters.get('min_confidence', 0.3)
        
        # Learned parameters
        self.historical_volatility = {}
        self.dynamic_std_multiplier = {}
        self.band_statistics = {}
        
        self.logger = logging.getLogger(f"{__name__}.{self.name}")
    
    def _train_implementation(self, data: pd.DataFrame, 
                            start_date: datetime, end_date: datetime) -> None:
        """
        Train Bollinger Bands model.
        
        Learns optimal band parameters based on historical performance.
        """
        # Filter training data
        train_data = data.loc[
            (data.index.get_level_values(0) >= start_date) & 
            (data.index.get_level_values(0) <= end_date)
        ]
        
        self.logger.info(f"Training on {len(train_data)} data points")
        
        # Calculate historical volatility per ticker
        for ticker, group in train_data.groupby(level='ticker'):
            returns = group['close'].pct_change()
            self.historical_volatility[ticker] = returns.std()
            
            if self.use_dynamic_bands:
                # Learn optimal std multiplier based on volatility regime
                vol_regime = self._classify_volatility_regime(returns)
                
                # Use wider bands in high volatility
                if vol_regime == 'high':
                    self.dynamic_std_multiplier[ticker] = self.num_std * 1.5
                elif vol_regime == 'low':
                    self.dynamic_std_multiplier[ticker] = self.num_std * 0.75
                else:
                    self.dynamic_std_multiplier[ticker] = self.num_std
            else:
                self.dynamic_std_multiplier[ticker] = self.num_std
        
        # Calculate band statistics for confidence scoring
        bb_data = self._calculate_bollinger_bands(train_data)
        
        for ticker, group in bb_data.groupby(level='ticker'):
            # Calculate percentage of time price is outside bands
            price = group['close']
            upper = group['bb_upper']
            lower = group['bb_lower']
            
            outside_bands = ((price > upper) | (price < lower)).mean()
            
            self.band_statistics[ticker] = {
                'outside_pct': outside_bands,
                'avg_band_width': (upper - lower).mean()
            }
        
        self.logger.info(
            f"Training complete. Learned parameters for {len(self.historical_volatility)} tickers"
        )
    
    def _predict_implementation(self, data: pd.DataFrame, 
                               date: datetime) -> pd.DataFrame:
        """
        Generate Bollinger Bands trading signals.
        
        Args:
            data: Market data with sufficient history
            date: Date to generate predictions for
            
        Returns:
            DataFrame with signal and confidence per ticker
        """
        # Validate date
        if date not in data.index.get_level_values(0):
            self.logger.warning(f"Date {date} not in data")
            return pd.DataFrame(columns=['signal', 'confidence'])
        
        # Get recent data for BB calculation
        lookback_date = date - timedelta(days=self.lookback_history)
        recent_data = data.loc[
            (data.index.get_level_values(0) >= lookback_date) & 
            (data.index.get_level_values(0) < date)
        ]
        
        # Calculate Bollinger Bands
        bb_data = self._calculate_bollinger_bands(recent_data)
        
        # Get tickers for prediction date
        tickers = data.loc[date].index.tolist()
        
        # Get current prices
        current_prices = data.loc[date, 'close']
        
        # Generate signals
        signals = []
        confidences = []
        
        for ticker in tickers:
            try:
                signal, confidence = self._generate_signal_for_ticker(
                    ticker, bb_data, current_prices.loc[ticker]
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
        
        # Apply minimum confidence filter
        result.loc[result['confidence'] < self.min_confidence, 'signal'] = 0
        
        self.logger.debug(
            f"Generated {(result['signal'] != 0).sum()} non-zero signals for {len(tickers)} tickers"
        )
        
        return result
    
    def _calculate_bollinger_bands(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate Bollinger Bands for all tickers.
        
        Returns:
            DataFrame with bb_upper, bb_middle, bb_lower columns
        """
        result_list = []
        
        for ticker, group in data.groupby(level='ticker'):
            # Sort by date
            group = group.sort_index(level='date')
            prices = group['close']
            
            # Calculate middle band (SMA)
            middle_band = prices.rolling(window=self.period).mean()
            
            # Calculate standard deviation
            std = prices.rolling(window=self.period).std()
            
            # Get std multiplier (dynamic or static)
            multiplier = self.dynamic_std_multiplier.get(ticker, self.num_std)
            
            # Calculate upper and lower bands
            upper_band = middle_band + (multiplier * std)
            lower_band = middle_band - (multiplier * std)
            
            # Create DataFrame
            ticker_result = pd.DataFrame({
                'close': prices,
                'bb_upper': upper_band,
                'bb_middle': middle_band,
                'bb_lower': lower_band,
                'bb_width': upper_band - lower_band
            })
            
            result_list.append(ticker_result)
        
        return pd.concat(result_list)
    
    def _generate_signal_for_ticker(self, ticker: str, 
                                    bb_data: pd.DataFrame, 
                                    current_price: float) -> Tuple[int, float]:
        """
        Generate signal and confidence for a single ticker.
        
        Returns:
            (signal, confidence) tuple
        """
        # Get latest BB data for this ticker
        ticker_bb = bb_data.loc[
            bb_data.index.get_level_values('ticker') == ticker
        ]
        
        if len(ticker_bb) == 0:
            return 0, 0.0
        
        # Get most recent BB values
        latest_date = ticker_bb.index.get_level_values(0).max()
        latest = ticker_bb.loc[latest_date]
        
        upper_band = latest['bb_upper']
        middle_band = latest['bb_middle']
        lower_band = latest['bb_lower']
        band_width = latest['bb_width']
        
        # Calculate position within bands
        if band_width > 0:
            band_position = (current_price - lower_band) / band_width
        else:
            band_position = 0.5  # Neutral if bands collapsed
        
        # Generate signal based on position
        signal = 0
        confidence = 0.0
        
        if band_position < 0:
            # Price below lower band - strong buy signal
            signal = 1
            # Confidence increases with distance below band
            confidence = min(abs(band_position), 1.0)
            
        elif band_position > 1:
            # Price above upper band - strong sell signal
            signal = -1
            # Confidence increases with distance above band
            confidence = min(abs(band_position - 1), 1.0)
            
        elif band_position < 0.2:
            # Price near lower band - buy signal
            signal = 1
            confidence = 0.2 - band_position
            
        elif band_position > 0.8:
            # Price near upper band - sell signal
            signal = -1
            confidence = band_position - 0.8
        
        # Adjust confidence based on band width
        # Narrower bands = less reliable signals
        if ticker in self.band_statistics:
            avg_width = self.band_statistics[ticker]['avg_band_width']
            if avg_width > 0:
                width_ratio = band_width / avg_width
                confidence *= min(width_ratio, 1.0)
        
        # Ensure confidence is in [0, 1]
        confidence = np.clip(confidence, 0.0, 1.0)
        
        return signal, confidence
    
    def _classify_volatility_regime(self, returns: pd.Series) -> str:
        """
        Classify volatility regime as low, medium, or high.
        
        Args:
            returns: Return series
            
        Returns:
            'low', 'medium', or 'high'
        """
        volatility = returns.std()
        
        # Define thresholds (can be made configurable)
        low_threshold = 0.01  # 1% daily std
        high_threshold = 0.03  # 3% daily std
        
        if volatility < low_threshold:
            return 'low'
        elif volatility > high_threshold:
            return 'high'
        else:
            return 'medium'
    
    def get_hyperparameter_space(self) -> Dict:
        """Define hyperparameter search space."""
        return {
            'period': {
                'type': 'categorical',
                'values': [15, 20, 25, 30],
                'default': 20,
                'description': 'Bollinger Band period',
                'affects_features': True
            },
            'num_std': {
                'type': 'float',
                'range': [1.5, 3.0],
                'step': 0.1,
                'default': 2.0,
                'description': 'Standard deviation multiplier',
                'affects_features': True
            },
            'use_dynamic_bands': {
                'type': 'categorical',
                'values': [True, False],
                'default': False,
                'description': 'Use volatility-adjusted bands'
            },
            'min_confidence': {
                'type': 'float',
                'range': [0.1, 0.5],
                'step': 0.05,
                'default': 0.3,
                'description': 'Minimum confidence threshold'
            }
        }
    
    def _get_model_state(self) -> Dict:
        """Get complete model state for serialization."""
        return {
            'period': self.period,
            'num_std': self.num_std,
            'use_dynamic_bands': self.use_dynamic_bands,
            'min_confidence': self.min_confidence,
            'historical_volatility': self.historical_volatility,
            'dynamic_std_multiplier': self.dynamic_std_multiplier,
            'band_statistics': self.band_statistics
        }
    
    def _set_model_state(self, state: Dict) -> None:
        """Restore model state from serialization."""
        self.period = state.get('period', 20)
        self.num_std = state.get('num_std', 2.0)
        self.use_dynamic_bands = state.get('use_dynamic_bands', False)
        self.min_confidence = state.get('min_confidence', 0.3)
        self.historical_volatility = state.get('historical_volatility', {})
        self.dynamic_std_multiplier = state.get('dynamic_std_multiplier', {})
        self.band_statistics = state.get('band_statistics', {})
```

---

## 10. Checklist for New Models

Use this checklist when implementing a new model:

### Implementation Checklist

- [ ] **Inherit from correct base class** (BaseModel, AuxiliaryModel, or MetaModel)
- [ ] **Set model category/type** in `__init__`
- [ ] **Extract all parameters** from config in `__init__`
- [ ] **Implement `_train_implementation`** with proper data filtering
- [ ] **Implement `_predict_implementation`** with look-ahead bias prevention
- [ ] **Return correct format** from predict (signal, confidence columns)
- [ ] **Ensure signals in {-1, 0, 1}** and confidences in [0, 1]
- [ ] **Implement `get_hyperparameter_space`** with all tunable parameters
- [ ] **Implement `_get_model_state`** with ALL learned parameters
- [ ] **Implement `_set_model_state`** to restore full state
- [ ] **Use vectorized operations** wherever possible
- [ ] **Handle missing data** gracefully
- [ ] **Add logging statements** for debugging
- [ ] **Include docstrings** for all methods
- [ ] **Test with multiple tickers** simultaneously

### Testing Checklist

- [ ] **Unit test: initialization**
- [ ] **Unit test: training**
- [ ] **Unit test: prediction format**
- [ ] **Unit test: state persistence**
- [ ] **Unit test: hyperparameter space**
- [ ] **Unit test: multiple tickers**
- [ ] **Unit test: insufficient data handling**
- [ ] **Integration test: with backtest**
- [ ] **Performance test: vectorization speed**
- [ ] **Validate: no look-ahead bias**

### Documentation Checklist

- [ ] **Model docstring** explaining strategy
- [ ] **Parameter descriptions** in hyperparameter space
- [ ] **YAML config file** created
- [ ] **Usage example** provided
- [ ] **Known limitations** documented
- [ ] **Recommended market conditions** described

---

## 11. Getting Help

If you encounter issues:

1. **Check the logs**: Enable DEBUG level logging
2. **Verify data format**: Use `data.head()` to inspect structure
3. **Test incrementally**: Start with simple predictions before complex logic
4. **Use provided examples**: Adapt MACD, RSI, or Bollinger Bands examples
5. **Check base class**: Ensure parent methods are called correctly
6. **Validate outputs**: Check signal/confidence ranges after each step

---

## Summary

Key points to remember:

1. **Always inherit from the appropriate base class**
2. **Never use future data** in predictions (check date comparisons carefully)
3. **Vectorize operations** for performance with multiple tickers
4. **Handle edge cases** (missing data, insufficient history, etc.)
5. **Save complete state** for reproducibility
6. **Test thoroughly** before deploying
7. **Document your assumptions** and limitations

Your model should be:
- **Self-contained**: All logic in one class
- **Configurable**: Parameters from config, not hardcoded
- **Testable**: Easy to unit test in isolation
- **Efficient**: Vectorized for multiple stocks
- **Robust**: Handles edge cases gracefully

Good luck implementing your models!
