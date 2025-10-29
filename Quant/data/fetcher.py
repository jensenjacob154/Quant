
"""
Data Module - Data Fetcher Component
======================================

Handles data acquisition from external sources like yfinance.
"""

import pandas as pd
import logging
from typing import List, Dict, Tuple
from datetime import datetime, timedelta
import time


# ============================================================================
# DATA FETCHER
# ============================================================================

class DataFetcher:
    """
    Fetch financial data from external sources.
    
    Currently supports yfinance with extensibility for other providers.
    """
    
    def __init__(self, config: Dict):
        """
        Initialize data fetcher.
        
        Args:
            config: Configuration dictionary with source settings
        """
        self.config = config
        self.source = config.get('source', 'yfinance')
        self.rate_limit = config.get('rate_limit', 2000)
        self.retry_attempts = config.get('retry_attempts', 3)
        self.retry_delay = config.get('retry_delay', 1)
        self.logger = logging.getLogger(__name__)
        
        # Initialize source-specific settings
        if self.source == 'yfinance':
            self._init_yfinance()
        elif self.source == 'alpha_vantage':
            self._init_alpha_vantage()
        else:
            raise ValueError(f"Unsupported data source: {self.source}")
    
    def _init_yfinance(self):
        """Initialize yfinance settings."""
        try:
            import yfinance as yf
            self.yf = yf
            self.logger.info("YFinance initialized successfully")
        except ImportError:
            raise ImportError("yfinance not installed. Run: pip install yfinance")
    
    def _init_alpha_vantage(self):
        """Initialize Alpha Vantage settings."""
        self.api_key = self.config.get('api_key')
        if not self.api_key:
            raise ValueError("Alpha Vantage requires API key")
        self.logger.info("Alpha Vantage initialized")
    
    def fetch_ohlcv(self, tickers: List[str], start_date: datetime,
                    end_date: datetime) -> pd.DataFrame:
        """
        Fetch OHLCV data for given tickers and date range.
        
        Args:
            tickers: List of ticker symbols
            start_date: Start date for data
            end_date: End date for data
            
        Returns:
            DataFrame with MultiIndex (date, ticker) and columns:
            ['open', 'high', 'low', 'close', 'volume', 'adj_close']
        """
        if self.source == 'yfinance':
            return self._fetch_yfinance(tickers, start_date, end_date)
        elif self.source == 'alpha_vantage':
            return self._fetch_alpha_vantage(tickers, start_date, end_date)
        else:
            raise ValueError(f"Unsupported source: {self.source}")
    
    def _fetch_yfinance(self, tickers: List[str], start_date: datetime,
                       end_date: datetime) -> pd.DataFrame:
        """Fetch data using yfinance."""
        data_frames = []
        failed_tickers = []
        
        for ticker in tickers:
            for attempt in range(self.retry_attempts):
                try:
                    self.logger.debug(f"Fetching {ticker} (attempt {attempt + 1})")
                    
                    # Download data
                    df = self.yf.download(
                        ticker,
                        start=start_date,
                        end=end_date,
                        progress=False,
                        auto_adjust=False
                    )
                    
                    if df.empty:
                        self.logger.warning(f"No data returned for {ticker}")
                        failed_tickers.append(ticker)
                        break
                    
                    # Add ticker column
                    df['ticker'] = ticker
                    df = df.reset_index()
                    # Rename columns to lowercase
                    df.columns = [c[0].lower().replace(' ', '_') for c in df.columns]
                    
                    # Ensure date column is named 'date'
                    if 'date' not in df.columns and 'index' in df.columns:
                        df = df.rename(columns={'index': 'date'})
                    
                    data_frames.append(df)
                    break
                    
                except Exception as e:
                    self.logger.warning(
                        f"Error fetching {ticker} (attempt {attempt + 1}): {e}"
                    )
                    
                    if attempt < self.retry_attempts - 1:
                        time.sleep(self.retry_delay)
                    else:
                        failed_tickers.append(ticker)
        
        if not data_frames:
            raise ValueError("No data fetched for any ticker")
        
        if failed_tickers:
            self.logger.warning(f"Failed to fetch data for: {failed_tickers}")
        
        # Combine all data
        combined = pd.concat(data_frames, ignore_index=True)
        
        # Ensure required columns exist
        required_cols = ['date', 'ticker', 'open', 'high', 'low', 'close', 'volume']
        
        # Add adj_close if not present
        if 'adj_close' not in combined.columns:
            if 'adj close' in combined.columns:
                combined = combined.rename(columns={'adj close': 'adj_close'})
            else:
                combined['adj_close'] = combined['close']
        
        # Select only required columns
        available_cols = [c for c in required_cols + ['adj_close'] if c in combined.columns]
        combined = combined[available_cols]
        
        # Create MultiIndex
        combined = combined.set_index(['date', 'ticker'])
        combined = combined.sort_index()
        
        self.logger.info(
            f"Fetched {len(combined)} rows for {len(tickers)} tickers "
            f"({len(tickers) - len(failed_tickers)} successful)"
        )
        
        return combined
    
    def _fetch_alpha_vantage(self, tickers: List[str], start_date: datetime,
                            end_date: datetime) -> pd.DataFrame:
        """Fetch data using Alpha Vantage API."""
        # Placeholder for Alpha Vantage implementation
        raise NotImplementedError("Alpha Vantage fetcher not yet implemented")
    
    def validate_data(self, data: pd.DataFrame) -> Tuple[bool, List[str]]:
        """
        Validate data quality.
        
        Args:
            data: DataFrame to validate
            
        Returns:
            (is_valid, error_messages) tuple
        """
        errors = []
        
        # Check for empty data
        if data.empty:
            errors.append("Data is empty")
            return False, errors
        
        # Check for missing values
        null_counts = data.isnull().sum()
        if null_counts.any():
            for col, count in null_counts[null_counts > 0].items():
                errors.append(f"Column '{col}' has {count} null values")
        
        # Check for negative prices
        price_cols = ['open', 'high', 'low', 'close']
        for col in price_cols:
            if col in data.columns:
                negative_count = (data[col] <= 0).sum()
                if negative_count > 0:
                    errors.append(
                        f"Column '{col}' has {negative_count} negative or zero values"
                    )
        
        # Check for negative volume
        if 'volume' in data.columns:
            negative_vol = (data['volume'] < 0).sum()
            if negative_vol > 0:
                errors.append(f"Volume has {negative_vol} negative values")
        
        # Check date ordering
        dates = data.index.get_level_values(0).unique()
        if not dates.is_monotonic_increasing:
            errors.append("Dates are not in chronological order")
        
        # Check for duplicate date-ticker pairs
        if data.index.duplicated().any():
            dup_count = data.index.duplicated().sum()
            errors.append(f"Found {dup_count} duplicate date-ticker pairs")
        
        is_valid = len(errors) == 0
        
        if not is_valid:
            self.logger.warning(f"Data validation failed: {len(errors)} errors found")
        
        return is_valid, errors
