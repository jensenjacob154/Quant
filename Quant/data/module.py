"""
Data Module - Updated with DataConfig Integration
==================================================

Main data interface using DataConfig and supporting LazyDataFrame.
"""

import numpy as np
import pandas as pd
import logging
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union
from datetime import datetime, timedelta
import pickle
import json

from Quant.config.types import DataConfig
from Quant.data.fetcher import DataFetcher
from Quant.data.cache import DataCache
from Quant.data.chunks import ChunkGenerator
from Quant.data.lazy_data import LazyDataFrame, LazyDataFrameFactory


class DataModule:
    """
    Main data module interface with DataConfig integration.
    
    Coordinates data fetching, caching, and feature computation.
    Supports both eager and lazy feature computation modes.
    """
    
    def __init__(self, config: Union[Dict, DataConfig], feature_engine=None):
        """
        Initialize data module.
        
        Args:
            config: DataConfig instance or configuration dictionary
            feature_engine: Optional FeatureEngine instance for lazy computation
        """
        # Convert dict to DataConfig if needed
        if isinstance(config, dict):
            self.config = DataConfig(**config)
        else:
            self.config = config
        
        self.logger = logging.getLogger(__name__)
        
        # Initialize components using DataConfig
        fetcher_config = {
            'source': self.config.sources.get('primary', {}).get('provider', 'yfinance'),
            'rate_limit': self.config.performance.get('rate_limit', 2000),
            'retry_attempts': self.config.performance.get('retry_attempts', 3),
            'retry_delay': self.config.performance.get('retry_delay', 1)
        }
        self.fetcher = DataFetcher(fetcher_config)
        
        cache_dir = self.config.cache.get('cache_dir', 'data/cache')
        cache_config = {
            'compression': self.config.cache.get('compression', 'gzip'),
            'format': self.config.cache.get('format', 'parquet'),
            'max_age_days': self.config.cache.get('max_age_days', 1),
            'max_cache_size_gb': self.config.cache.get('max_cache_size_gb', 10)
        }
        self.cache = DataCache(cache_dir=cache_dir, config=cache_config)
        
        # Feature engine for lazy computation
        self.feature_engine = feature_engine
        self.lazy_feature_factory = None
        if feature_engine:
            self.lazy_feature_factory = LazyDataFrameFactory(feature_engine)
        
        # Data quality settings from config
        self.quality_config = self.config.quality_checks
        self.remove_zero_volume = self.quality_config.get('remove_zero_volume', True)
        self.remove_zero_price = self.quality_config.get('remove_zero_price', True)
        self.fill_method = self.quality_config.get('fill_method', 'forward')
        self.max_missing_pct = self.quality_config.get('max_missing_pct', 0.05)
        
        self.logger.info(f"DataModule initialized with DataConfig")
    
    def fetch(self, tickers: Optional[List[str]] = None,
              start_date: Optional[datetime] = None,
              end_date: Optional[datetime] = None,
              features: Optional[List[str]] = None) -> LazyDataFrame:
        """
        Fetch data with optional features.
        
        Args:
            tickers: List of ticker symbols (uses config if None)
            start_date: Start date (uses config if None)
            end_date: End date (uses config if None)
            features: Optional list of features to compute (eager mode only)
            lazy: If True, return LazyDataFrame for on-demand computation
            
        Returns:
            DataFrame or LazyDataFrame with OHLCV + optional features
        """
        # Use config defaults if not provided
        if tickers is None:
            tickers = self._get_tickers_from_config()
        
        if start_date is None or end_date is None:
            date_range = self._get_date_range_from_config()
            start_date = start_date or date_range['start']
            end_date = end_date or date_range['end']
        
        self.logger.info(
            f"Fetching data for {len(tickers)} tickers from "
            f"{start_date.date()} to {end_date.date()}"
        )
        
        # Check cache first
        data = self.cache.get(tickers, start_date, end_date)
        
        if data is None:
            # Fetch raw data
            self.logger.info("Cache miss - fetching from source")
            data = self.fetcher.fetch_ohlcv(tickers, start_date, end_date)
            
            # Validate data
            is_valid, errors = self.fetcher.validate_data(data)
            if not is_valid:
                self.logger.warning(f"Data validation issues: {errors}")
            
            # Apply quality checks
            data = self._apply_quality_checks(data)
            
            # Cache the data
            self.cache.set(data, tickers, start_date, end_date)
        
        if not self.lazy_feature_factory:
            raise ValueError("Lazy mode requires feature_engine to be set")
        
        self.logger.info("Returning LazyDataFrame")
        return self.lazy_feature_factory.create(data)
    
    def fetch_chunks(self, tickers: Optional[List[str]] = None,
                    stocks_per_chunk: Optional[int] = None,
                    start_date: Optional[datetime] = None,
                    end_date: Optional[datetime] = None,
                    train_test_ratio: Optional[float] = None,
                    features: Optional[List[str]] = None,
                    seed: Optional[int] = None) -> Tuple[List, List]:
        """
        Generate training and testing data chunks.
        
        Args:
            tickers: List of ticker symbols (uses config if None)
            stocks_per_chunk: Target stocks per chunk (uses config if None)
            start_date: Start date (uses config if None)
            end_date: End date (uses config if None)
            train_test_ratio: Train/test split (uses config if None)
            features: return LazyDataFrame instances
            seed: Random seed for reproducibility
            
        Returns:
            (training_data_list, testing_data_list) tuple
        """
        # Use config defaults
        if tickers is None:
            tickers = self._get_tickers_from_config()
        
        if start_date is None or end_date is None:
            date_range = self._get_date_range_from_config()
            start_date = start_date or date_range['start']
            end_date = end_date or date_range['end']
        
        if stocks_per_chunk is None:
            stocks_per_chunk = self.config.cross_validation.get('stocks_per_chunk', 10)
        
        if train_test_ratio is None:
            train_test_ratio = self.config.cross_validation.get('train_test_ratio', 0.8)
        
        self.logger.info(
            f"Generating data chunks: {len(tickers)} tickers, "
            f"{stocks_per_chunk} per chunk, {train_test_ratio:.0%} train/test split"
        )
        
        # Generate chunk structure
        generator = ChunkGenerator(seed)
        train_chunks, test_chunks = generator.generate_chunks(
            tickers, stocks_per_chunk, train_test_ratio
        )
        
        # Fetch data for each training chunk
        train_data = []
        for i, chunk_tickers in enumerate(train_chunks):
            # Remove None padding
            valid_tickers = [t for t in chunk_tickers if t is not None]
            
            self.logger.debug(f"Fetching training chunk {i+1}/{len(train_chunks)}")
            chunk_data = self.fetch(
                valid_tickers, start_date, end_date,
                features=features, lazy=lazy
            )
            train_data.append(chunk_data)
        
        # Fetch data for each testing chunk
        test_data = []
        for i, chunk_tickers in enumerate(test_chunks):
            valid_tickers = [t for t in chunk_tickers if t is not None]
            
            self.logger.debug(f"Fetching testing chunk {i+1}/{len(test_chunks)}")
            chunk_data = self.fetch(
                valid_tickers, start_date, end_date,
                features=features, lazy=lazy
            )
            test_data.append(chunk_data)
        
        self.logger.info(
            f"Generated {len(train_data)} training chunks and "
            f"{len(test_data)} testing chunks"
        )
        
        return train_data, test_data
    
    def _get_tickers_from_config(self) -> List[str]:
        """Extract ticker list from config."""
        universe = self.config.universe
        
        # Direct ticker list
        if 'tickers' in universe and universe['tickers']:
            return universe['tickers']
        
        # Ticker file
        if 'ticker_file' in universe:
            ticker_file = Path(universe['ticker_file'])
            if ticker_file.exists():
                with open(ticker_file, 'r') as f:
                    return [line.strip() for line in f if line.strip()]
        
        # Predefined universe
        if 'predefined' in universe:
            from Quant.data.module import load_ticker_universe
            return load_ticker_universe(universe['predefined'])
        
        raise ValueError("No ticker universe defined in config")
    
    def _get_date_range_from_config(self, range_name: str = 'train') -> Dict:
        """Extract date range from config."""
        date_ranges = self.config.date_ranges
        
        if range_name not in date_ranges:
            range_name = list(date_ranges.keys())[0]
        
        range_config = date_ranges[range_name]
        
        return {
            'start': self._parse_date(range_config['start']),
            'end': self._parse_date(range_config['end'])
        }
    
    def _parse_date(self, date_str: Union[str, datetime]) -> datetime:
        """Parse date string to datetime."""
        if isinstance(date_str, datetime):
            return date_str
        
        return datetime.strptime(date_str, '%Y-%m-%d')
    
    def _apply_quality_checks(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply data quality checks and cleaning.
        
        Args:
            data: Raw data
            
        Returns:
            Cleaned data
        """
        original_rows = len(data)
        
        # Remove zero volume
        if self.remove_zero_volume and 'volume' in data.columns:
            data = data[data['volume'] > 0]
            removed = original_rows - len(data)
            if removed > 0:
                self.logger.debug(f"Removed {removed} rows with zero volume")
        
        # Remove zero/negative prices
        if self.remove_zero_price:
            price_cols = ['open', 'high', 'low', 'close']
            for col in price_cols:
                if col in data.columns:
                    before = len(data)
                    data = data[data[col] > 0]
                    removed = before - len(data)
                    if removed > 0:
                        self.logger.debug(
                            f"Removed {removed} rows with invalid {col} prices"
                        )
        
        # Handle missing values
        if self.fill_method and self.fill_method != 'drop':
            if self.fill_method == 'forward':
                data = data.groupby(level='ticker').ffill()
            elif self.fill_method == 'backward':
                data = data.groupby(level='ticker').bfill()
            elif self.fill_method == 'interpolate':
                data = data.groupby(level='ticker').apply(
                    lambda x: x.interpolate(method='linear')
                )
        
        # Remove tickers with too much missing data
        if self.max_missing_pct > 0:
            missing_pct = data.groupby(level='ticker').apply(
                lambda x: x.isnull().mean().mean()
            )
            
            bad_tickers = missing_pct[missing_pct > self.max_missing_pct].index.tolist()
            
            if bad_tickers:
                self.logger.warning(
                    f"Removing {len(bad_tickers)} tickers with >{self.max_missing_pct:.0%} missing data"
                )
                data = data.drop(bad_tickers, level='ticker')
        
        # Final drop of any remaining NaNs
        data = data.dropna()
        
        final_rows = len(data)
        if final_rows < original_rows:
            self.logger.info(
                f"Quality checks removed {original_rows - final_rows} rows "
                f"({(1 - final_rows/original_rows)*100:.1f}%)"
            )
        
        return data
    
    def validate_data(self, data: pd.DataFrame) -> Tuple[bool, List[str]]:
        """
        Validate data quality.
        
        Args:
            data: DataFrame to validate
            
        Returns:
            (is_valid, error_messages) tuple
        """
        return self.fetcher.validate_data(data)
    
    def clear_cache(self, tickers: Optional[List[str]] = None,
                   date_range: Optional[Tuple[datetime, datetime]] = None) -> None:
        """
        Clear cache entries.
        
        Args:
            tickers: Optional list of tickers to clear
            date_range: Optional date range to clear
        """
        self.cache.clear_cache(tickers, date_range)
    
    def get_cache_stats(self) -> Dict:
        """
        Get cache statistics.
        
        Returns:
            Dictionary with cache statistics
        """
        return self.cache.get_cache_stats()
    
    def set_feature_engine(self, feature_engine) -> None:
        """
        Set or update the feature engine for lazy computation.
        
        Args:
            feature_engine: FeatureEngine instance
        """
        self.feature_engine = feature_engine
        self.lazy_feature_factory = LazyDataFrameFactory(feature_engine)
        self.logger.info("Feature engine updated")
