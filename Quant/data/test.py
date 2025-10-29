
"""
Data Module - Example Usage and Unit Tests
==========================================

Contains demonstration code and the TestDataModule class.
"""

import numpy as np
import pandas as pd
import logging
from datetime import datetime
import time

# Import necessary components from the refactored data module
from Quant.data.module import DataModule
from Quant.data.fetcher import DataFetcher
from Quant.data.cache import DataCache
from Quant.data.chunks import ChunkGenerator


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    """Example usage of the data module."""
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Configuration
    config = {
        'fetcher': {
            'source': 'yfinance',
            'rate_limit': 2000,
            'retry_attempts': 3,
            'retry_delay': 1
        },
        'cache_dir': 'data/cache',
        'cache': {
            'compression': 'gzip',
            'format': 'parquet',
            'max_age_days': 1,
            'max_cache_size_gb': 10
        },
        'quality_checks': {
            'remove_zero_volume': True,
            'remove_zero_price': True,
            'fill_method': 'forward',
            'max_missing_pct': 0.05
        }
    }
    
    # Create data module
    data_module = DataModule(config)
    
    # Example 1: Simple fetch
    print("\n" + "="*60)
    print("Example 1: Simple Fetch")
    print("="*60)
    
    tickers = ['AAPL', 'GOOGL', 'MSFT']
    start_date = datetime(2023, 1, 1)
    end_date = datetime(2023, 12, 31)
    
    data = data_module.fetch(
        tickers=tickers,
        start_date=start_date,
        end_date=end_date,
        features=None
    )
    
    print(f"\nFetched data shape: {data.shape}")
    print(f"Columns: {data.columns.tolist()}")
    print(f"\nFirst few rows:")
    print(data.head())
    
    # Example 2: Fetch with cache
    print("\n" + "="*60)
    print("Example 2: Fetch with Cache (should be instant)")
    print("="*60)
    
    start_time = time.time()
    
    data_cached = data_module.fetch(
        tickers=tickers,
        start_date=start_date,
        end_date=end_date,
        features=None
    )
    
    elapsed = time.time() - start_time
    print(f"Fetch time: {elapsed:.3f} seconds")
    
    # Example 3: Generate chunks
    print("\n" + "="*60)
    print("Example 3: Generate Data Chunks")
    print("="*60)
    
    all_tickers = ['AAPL', 'GOOGL', 'MSFT', 'AMZN', 'TSLA',
                   'NVDA', 'META', 'JPM', 'V', 'WMT']
    
    train_chunks, test_chunks = data_module.fetch_chunks(
        tickers=all_tickers,
        stocks_per_chunk=3,
        start_date=datetime(2023, 1, 1),
        end_date=datetime(2023, 6, 30),
        train_test_ratio=0.8,
        features=None,
        seed=42
    )
    
    print(f"\nNumber of training chunks: {len(train_chunks)}")
    print(f"Number of testing chunks: {len(test_chunks)}")
    
    print("\nTraining chunk sizes:")
    for i, chunk in enumerate(train_chunks):
        n_tickers = len(chunk.index.get_level_values('ticker').unique())
        print(f"  Chunk {i+1}: {n_tickers} tickers, {len(chunk)} rows")
    
    print("\nTesting chunk sizes:")
    for i, chunk in enumerate(test_chunks):
        n_tickers = len(chunk.index.get_level_values('ticker').unique())
        print(f"  Chunk {i+1}: {n_tickers} tickers, {len(chunk)} rows")
    
    # Example 4: Cache statistics
    print("\n" + "="*60)
    print("Example 4: Cache Statistics")
    print("="*60)
    
    stats = data_module.get_cache_stats()
    print(f"\nCache statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    # Example 5: Data validation
    print("\n" + "="*60)
    print("Example 5: Data Validation")
    print("="*60)
    
    is_valid, errors = data_module.validate_data(data)
    
    if is_valid:
        print("✓ Data validation passed")
    else:
        print("✗ Data validation failed:")
        for error in errors:
            print(f"  - {error}")
    
    # Example 6: Clear specific cache entries
    print("\n" + "="*60)
    print("Example 6: Clear Cache")
    print("="*60)
    
    print("Clearing cache for AAPL...")
    data_module.clear_cache(tickers=['AAPL'])
    
    stats_after = data_module.get_cache_stats()
    print(f"Cache entries after clearing: {stats_after['num_entries']}")


# ============================================================================
# TESTING
# ============================================================================

class TestDataModule:
    """
    Unit tests for data module.
    
    Usage:
        python -m pytest data_module.py
    """
    
    def test_data_fetcher_initialization(self):
        """Test DataFetcher initializes correctly."""
        config = {'source': 'yfinance'}
        fetcher = DataFetcher(config)
        
        assert fetcher.source == 'yfinance'
        assert fetcher.rate_limit == 2000
    
    def test_cache_key_generation(self):
        """Test cache key generation is consistent."""
        cache = DataCache('test_cache')
        
        tickers1 = ['AAPL', 'GOOGL']
        tickers2 = ['GOOGL', 'AAPL']  # Different order
        start = datetime(2023, 1, 1)
        end = datetime(2023, 12, 31)
        
        key1 = cache._generate_key(tickers1, start, end)
        key2 = cache._generate_key(tickers2, start, end)
        
        # Keys should be identical (order-independent)
        assert key1 == key2
    
    def test_chunk_generation_deterministic(self):
        """Test chunk generation is deterministic with seed."""
        tickers = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J']
        
        gen1 = ChunkGenerator(seed=42)
        train1, test1 = gen1.generate_chunks(tickers, 3, 0.8)
        
        gen2 = ChunkGenerator(seed=42)
        train2, test2 = gen2.generate_chunks(tickers, 3, 0.8)
        
        # Should produce identical results
        assert train1 == train2
        assert test1 == test2
    
    def test_chunk_generation_balance(self):
        """Test chunks are balanced."""
        tickers = list(range(95))  # 95 tickers
        
        gen = ChunkGenerator(seed=42)
        train, test = gen.generate_chunks(tickers, 10, 0.8)
        
        # Check training chunks
        # Should be 8 chunks: 10, 10, 10, 10, 9, 9, 9, 9
        assert len(train) == 8
        
        train_sizes = [
            len([t for t in chunk if t is not None])
            for chunk in train
        ]
        
        # First 4 should have 10, last 4 should have 9
        assert train_sizes[:4] == [10, 10, 10, 10]
        assert train_sizes[4:] == [9, 9, 9, 9]
        
        # Check testing chunks
        # Should be 2 chunks: 10, 9
        assert len(test) == 2
        
        test_sizes = [
            len([t for t in chunk if t is not None])
            for chunk in test
        ]
        
        assert test_sizes == [10, 9]
    
    def test_chunk_generation_train_test_split(self):
        """Test train/test split ratio is correct."""
        tickers = list(range(100))
        
        gen = ChunkGenerator(seed=42)
        train, test = gen.generate_chunks(tickers, 10, 0.8)
        
        # Count total tickers in train and test
        train_count = sum(
            len([t for t in chunk if t is not None])
            for chunk in train
        )
        
        test_count = sum(
            len([t for t in chunk if t is not None])
            for chunk in test
        )
        
        assert train_count + test_count == 100
        assert train_count == 80
        assert test_count == 20
    
    def test_quality_checks_remove_zero_volume(self):
        """Test zero volume removal."""
        # Create test data with zero volume
        dates = pd.date_range('2023-01-01', periods=5)
        data = pd.DataFrame({
            'date': dates.tolist() * 2,
            'ticker': ['AAPL'] * 5 + ['GOOGL'] * 5,
            'close': [100, 101, 102, 103, 104] * 2,
            'volume': [1000, 0, 1000, 1000, 0] * 2
        })
        data = data.set_index(['date', 'ticker'])
        
        config = {
            'fetcher': {'source': 'yfinance'},
            'quality_checks': {
                'remove_zero_volume': True,
                'remove_zero_price': False
            }
        }
        
        module = DataModule(config)
        cleaned = module._apply_quality_checks(data)
        
        # Should have removed 4 rows (2 per ticker)
        assert len(cleaned) == 6
        assert (cleaned['volume'] > 0).all()
    
    def test_quality_checks_fill_forward(self):
        """Test forward fill of missing values."""
        dates = pd.date_range('2023-01-01', periods=5)
        data = pd.DataFrame({
            'date': dates,
            'ticker': 'AAPL',
            'close': [100, np.nan, np.nan, 103, 104],
            'volume': [1000, 1000, 1000, 1000, 1000]
        })
        data = data.set_index(['date', 'ticker'])
        
        config = {
            'fetcher': {'source': 'yfinance'},
            'quality_checks': {
                'remove_zero_volume': False,
                'remove_zero_price': False,
                'fill_method': 'forward'
            }
        }
        
        module = DataModule(config)
        cleaned = module._apply_quality_checks(data)
        
        # NaN values should be filled forward
        expected = [100, 100, 100, 103, 104]
        assert cleaned['close'].tolist() == expected
