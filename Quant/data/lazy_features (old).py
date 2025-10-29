"""
LazyFeatureDataFrame - Lazy Feature Computation Wrapper
========================================================

Wraps a pandas DataFrame to compute features on-demand using FeatureEngine.
"""

import pandas as pd
import logging
from typing import List, Optional, Set, Any
from datetime import datetime


class LazyFeatureDataFrame:
    """
    Wrapper around DataFrame that computes features lazily on access.
    
    Features are computed on-demand when accessed and cached for future use.
    This allows models to request features without pre-computing everything.
    """
    
    def __init__(self, data: pd.DataFrame, feature_engine: Any):
        """
        Initialize lazy feature DataFrame.
        
        Args:
            data: Base DataFrame with OHLCV data
            feature_engine: FeatureEngine instance for computing features
        """
        self._data = data.copy()
        self._feature_engine = feature_engine
        self._computed_features: Set[str] = set(data.columns)
        self._base_columns = set(data.columns)
        self.logger = logging.getLogger(__name__)
    
    def __getitem__(self, key):
        """Get column(s), computing features if needed."""
        if isinstance(key, str):
            # Single column access
            return self._get_column(key)
        elif isinstance(key, list):
            # Multiple column access
            return self._get_columns(key)
        else:
            # Pass through to underlying DataFrame
            return self._data[key]
    
    def _get_column(self, column: str) -> pd.Series:
        """Get a single column, computing if necessary."""
        if column not in self._computed_features:
            self._compute_feature(column)
        
        return self._data[column]
    
    def _get_columns(self, columns: List[str]) -> pd.DataFrame:
        """Get multiple columns, computing any that are missing."""
        missing = [col for col in columns if col not in self._computed_features]
        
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
                    self._computed_features.add(feature)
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
        missing = [f for f in features if f not in self._computed_features]
        
        if missing:
            self._compute_features(missing)
    
    def has_feature(self, feature: str) -> bool:
        """Check if feature is available (computed or computable)."""
        if feature in self._computed_features:
            return True
        
        # Check if feature engine can compute it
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
    def computed_features(self) -> Set[str]:
        """Get set of already computed features."""
        return self._computed_features.copy()
    
    @property
    def base_columns(self) -> Set[str]:
        """Get set of base (non-computed) columns."""
        return self._base_columns.copy()
    
    def to_dataframe(self, features: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Convert to regular DataFrame, optionally ensuring features exist.
        
        Args:
            features: Optional list of features to ensure are computed
            
        Returns:
            Regular pandas DataFrame
        """
        if features:
            self.ensure_features(features)
        
        return self._data.copy()
    
    def get_available_features(self) -> List[str]:
        """Get list of all features that can be computed."""
        available = list(self._computed_features)
        
        # Add features that can be computed
        for base_name in self._feature_engine.list_available_features():
            # Could enumerate parameterized versions, but would be very long
            # For now, just return base names
            if base_name not in available:
                available.append(base_name)
        
        return sorted(available)
    
    def groupby(self, *args, **kwargs):
        """Pass through groupby to underlying DataFrame."""
        return self._data.groupby(*args, **kwargs)
    
    def loc(self, *args, **kwargs):
        """Pass through loc to underlying DataFrame."""
        if kwargs:  # Only print if there's at least one kwarg
            print("Received kwargs:")
            for key, value in kwargs.items():
                print(f"  {key} = {value}")
        return self._data.loc.__getitem__(args if len(args) > 1 else args[0])

    def iloc(self, *args, **kwargs):
        """Pass through iloc to underlying DataFrame."""
        if kwargs:  # Only print if there's at least one kwarg
            print("Received kwargs:")
            for key, value in kwargs.items():
                print(f"  {key} = {value}")
        return self._data.iloc.__getitem__(args if len(args) > 1 else args[0])

    
    def __len__(self):
        """Return length of DataFrame."""
        return len(self._data)
    
    def __repr__(self):
        """String representation."""
        return (
            f"LazyFeatureDataFrame(\n"
            f"  shape={self.shape},\n"
            f"  computed_features={len(self._computed_features)},\n"
            f"  base_columns={list(self._base_columns)}\n"
            f")"
        )
    
    def head(self, n=5):
        """Return first n rows."""
        return self._data.head(n)
    
    def tail(self, n=5):
        """Return last n rows."""
        return self._data.tail(n)


class LazyFeatureDataFrameFactory:
    """
    Factory for creating LazyFeatureDataFrame instances.
    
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
    
    def create(self, data: pd.DataFrame) -> LazyFeatureDataFrame:
        """
        Create a LazyFeatureDataFrame from base data.
        
        Args:
            data: Base DataFrame with OHLCV data
            
        Returns:
            LazyFeatureDataFrame instance
        """
        return LazyFeatureDataFrame(data, self.feature_engine)
    
    def wrap_if_needed(self, data: Any) -> LazyFeatureDataFrame:
        """
        Wrap data in LazyFeatureDataFrame if it isn't already.
        
        Args:
            data: Either DataFrame or LazyFeatureDataFrame
            
        Returns:
            LazyFeatureDataFrame instance
        """
        if isinstance(data, LazyFeatureDataFrame):
            return data
        elif isinstance(data, pd.DataFrame):
            return self.create(data)
        else:
            raise TypeError(f"Expected DataFrame or LazyFeatureDataFrame, got {type(data)}")
