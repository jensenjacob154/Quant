"""
LazyDataFrame - Simplified Lazy Feature Computation
====================================================

A DataFrame wrapper that computes features on-demand when columns are accessed.
Contains all OHLCV data and computes technical indicators transparently.
"""

import pandas as pd
import numpy as np
import logging
from typing import List, Optional, Set, Any, Union


class LazyDataFrame:
    """
    DataFrame wrapper with lazy feature computation.
    
    All OHLCV data is stored internally. When you access a column that doesn't
    exist yet, it automatically computes the feature using the FeatureEngine.
    
    Usage:
        lazy_df = LazyDataFrame(ohlcv_data, feature_engine)
        
        # Access existing column - returns immediately
        close_prices = lazy_df['close']
        
        # Access non-existent feature - computes automatically
        sma = lazy_df['SMA_20']  # Computes and caches SMA_20
        
        # Get multiple columns
        features = lazy_df[['close', 'SMA_20', 'RSI_14']]
    """
    
    def __init__(self, data: pd.DataFrame, feature_engine: Any):
        """
        Initialize lazy DataFrame.
        
        Args:
            data: Base DataFrame with OHLCV data (MultiIndex: date, ticker)
            feature_engine: FeatureEngine instance for computing features
        """
        self._data = data.copy()
        self._feature_engine = feature_engine
        self._base_columns = set(data.columns)
        self.logger = logging.getLogger(__name__)
    
    def __getitem__(self, key):
        """
        Get column(s), computing features if needed.
        
        Supports:
            - Single column: lazy_df['close']
            - Multiple columns: lazy_df[['close', 'SMA_20']]
            - Boolean indexing: lazy_df[lazy_df['close'] > 100]
            - Slice indexing: lazy_df[0:10]
        """
        if isinstance(key, str):
            # Single column access
            return self._get_column(key)
        
        elif isinstance(key, list):
            # Multiple column access
            return self._get_columns(key)
        
        elif isinstance(key, pd.Series):
            # Boolean indexing
            return LazyDataFrame(self._data[key], self._feature_engine)
        
        else:
            # Pass through to underlying DataFrame (slicing, loc, iloc, etc.)
            result = self._data[key]
            if isinstance(result, pd.DataFrame):
                return LazyDataFrame(result, self._feature_engine)
            return result
    
    def __setitem__(self, key: str, value):
        """Set column value."""
        self._data[key] = value
    
    def _get_column(self, column: str) -> pd.Series:
        """Get a single column, computing if necessary."""
        if column not in self._data.columns:
            self._compute_feature(column)
        
        return self._data[column]
    
    def _get_columns(self, columns: List[str]) -> pd.DataFrame:
        """Get multiple columns, computing any that are missing."""
        missing = [col for col in columns if col not in self._data.columns]
        
        if missing:
            self._compute_features(missing)
        
        return self._data[columns]
    
    def _compute_feature(self, feature_name: str) -> None:
        """Compute a single feature."""
        self._compute_features([feature_name])
    
    def _compute_features(self, feature_names: List[str]) -> None:
        """
        Compute multiple features at once.
        
        Args:
            feature_names: List of feature names to compute
            
        Raises:
            ValueError: If feature cannot be computed
        """
        if not feature_names:
            return
        
        self.logger.debug(f"Computing {len(feature_names)} features: {feature_names}")
        
        try:
            # Use feature engine to compute features
            result = self._feature_engine.compute_features(self._data, feature_names)
            
            # Update internal data with new features
            for feature in feature_names:
                if feature in result.columns:
                    self._data[feature] = result[feature]
                else:
                    raise ValueError(f"Feature '{feature}' was not computed by feature engine")
            
            self.logger.debug(f"Successfully computed: {feature_names}")
            
        except Exception as e:
            self.logger.error(f"Failed to compute features {feature_names}: {e}")
            raise ValueError(f"Unable to compute features {feature_names}: {e}")
    
    def ensure_features(self, features: List[str]) -> None:
        """
        Ensure all requested features are computed.
        
        Args:
            features: List of feature names
            
        Raises:
            ValueError: If any feature cannot be computed
        """
        missing = [f for f in features if f not in self._data.columns]
        
        if missing:
            print("Had:", self._data.columns)
            print("Was missing:", missing)
            self._compute_features(missing)
    
    def has_column(self, column: str) -> bool:
        """Check if column exists (already computed)."""
        return column in self._data.columns
    
    def can_compute(self, feature: str) -> bool:
        """Check if feature can be computed by feature engine."""
        base_name, _ = self._feature_engine.parse_feature_name(feature)
        return base_name in self._feature_engine.feature_registry
    
    @property
    def columns(self):
        """Return current computed columns."""
        return self._data.columns
    
    @property
    def index(self):
        """Return DataFrame index."""
        return self._data.index
    
    @property
    def shape(self):
        """Return DataFrame shape."""
        return self._data.shape
    
    @property
    def loc(self):
        """Label-based indexing."""
        return _LazyLocIndexer(self)
    
    @property
    def iloc(self):
        """Integer-based indexing."""
        return _LazyILocIndexer(self)
    
    @property
    def computed_columns(self) -> Set[str]:
        """Get set of all currently computed columns."""
        return set(self._data.columns)
    
    @property
    def base_columns(self) -> Set[str]:
        """Get set of base (OHLCV) columns."""
        return self._base_columns.copy()
    
    @property
    def computed_features(self) -> Set[str]:
        """Get set of computed features (excluding base columns)."""
        return set(self._data.columns) - self._base_columns
    
    def to_pandas(self, features: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Convert to regular pandas DataFrame.
        
        Args:
            features: Optional list of features to ensure are computed first
            
        Returns:
            Regular pandas DataFrame
        """
        if features:
            self.ensure_features(features)
        
        return self._data.copy()
    
    def groupby(self, *args, **kwargs):
        """Pass through groupby to underlying DataFrame."""
        return self._data.groupby(*args, **kwargs)
    
    def __len__(self):
        """Return length of DataFrame."""
        return len(self._data)
    
    def __repr__(self):
        """String representation."""
        computed_features = len(self.computed_features)
        return (
            f"LazyDataFrame(\n"
            f"  shape={self.shape},\n"
            f"  base_columns={list(self._base_columns)},\n"
            f"  computed_features={computed_features}\n"
            f")"
        )
    
    def __str__(self):
        """String representation."""
        return self.__repr__()
    
    def head(self, n=5):
        """Return first n rows."""
        return LazyDataFrame(self._data.head(n), self._feature_engine)
    
    def tail(self, n=5):
        """Return last n rows."""
        return LazyDataFrame(self._data.tail(n), self._feature_engine)
    
    def copy(self):
        """Create a copy of this LazyDataFrame."""
        return LazyDataFrame(self._data.copy(), self._feature_engine)
    
    def describe(self):
        """Statistical description of data."""
        return self._data.describe()
    
    def isna(self):
        """Detect missing values."""
        return self._data.isna()
    
    def dropna(self, *args, **kwargs):
        """Drop missing values."""
        return LazyDataFrame(self._data.dropna(*args, **kwargs), self._feature_engine)
    
    def fillna(self, *args, **kwargs):
        """Fill missing values."""
        return LazyDataFrame(self._data.fillna(*args, **kwargs), self._feature_engine)


class _LazyLocIndexer:
    """Wrapper for .loc indexing that maintains LazyDataFrame."""
    
    def __init__(self, lazy_df: LazyDataFrame):
        self._lazy_df = lazy_df
    
    def __getitem__(self, key):
        result = self._lazy_df._data.loc[key]
        if isinstance(result, pd.DataFrame):
            return LazyDataFrame(result, self._lazy_df._feature_engine)
        return result


class _LazyILocIndexer:
    """Wrapper for .iloc indexing that maintains LazyDataFrame."""
    
    def __init__(self, lazy_df: LazyDataFrame):
        self._lazy_df = lazy_df
    
    def __getitem__(self, key):
        result = self._lazy_df._data.iloc[key]
        if isinstance(result, pd.DataFrame):
            return LazyDataFrame(result, self._lazy_df._feature_engine)
        return result


class LazyDataFrameFactory:
    """
    Factory for creating LazyDataFrame instances.
    
    Maintains reference to feature engine for consistent feature computation.
    """
    
    def __init__(self, feature_engine: Any):
        """
        Initialize factory.
        
        Args:
            feature_engine: FeatureEngine instance
        """
        self.feature_engine = feature_engine
        self.logger = logging.getLogger(__name__)
    
    def create(self, data: pd.DataFrame) -> LazyDataFrame:
        """
        Create a LazyDataFrame from base data.
        
        Args:
            data: Base DataFrame with OHLCV data
            
        Returns:
            LazyDataFrame instance
        """
        return LazyDataFrame(data, self.feature_engine)
    
    def from_dict(self, data_dict: dict) -> LazyDataFrame:
        """Create LazyDataFrame from dictionary."""
        df = pd.DataFrame(data_dict)
        return LazyDataFrame(df, self.feature_engine)
