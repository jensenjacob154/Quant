
"""
Data Module - Data Cache Component
======================================

Handles caching and retrieval of financial data.
"""

import pandas as pd
import logging
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from datetime import datetime, timedelta
import hashlib
import json


# ============================================================================
# DATA CACHE
# ============================================================================

class DataCache:
    """
    Cache for fetched financial data.
    
    Uses Parquet format with gzip compression for efficient storage.
    """
    
    def __init__(self, cache_dir: str = "data/cache", config: Optional[Dict] = None):
        """
        Initialize data cache.
        
        Args:
            cache_dir: Directory for cache files
            config: Optional configuration dictionary
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        self.config = config or {}
        self.compression = self.config.get('compression', 'gzip')
        self.format = self.config.get('format', 'parquet')
        self.max_age_days = self.config.get('max_age_days', 1)
        self.max_cache_size_gb = self.config.get('max_cache_size_gb', 10)
        
        self.logger = logging.getLogger(__name__)
        
        # Create metadata file if it doesn't exist
        self.metadata_file = self.cache_dir / 'cache_metadata.json'
        self._init_metadata()
    
    def _init_metadata(self):
        """Initialize or load cache metadata."""
        if self.metadata_file.exists():
            with open(self.metadata_file, 'r') as f:
                self.metadata = json.load(f)
        else:
            self.metadata = {
                'entries': {},
                'total_size_bytes': 0
            }
            self._save_metadata()
    
    def _save_metadata(self):
        """Save cache metadata to disk."""
        with open(self.metadata_file, 'w') as f:
            json.dump(self.metadata, f, indent=2, default=str)
    
    def get(self, tickers: List[str], start_date: datetime,
            end_date: datetime) -> Optional[pd.DataFrame]:
        """
        Retrieve data from cache if available and not stale.
        
        Args:
            tickers: List of ticker symbols
            start_date: Start date
            end_date: End date
            
        Returns:
            DataFrame if cached, None otherwise
        """
        cache_key = self._generate_key(tickers, start_date, end_date)
        cache_file = self.cache_dir / f"{cache_key}.parquet"
        
        if not cache_file.exists():
            self.logger.debug(f"Cache miss: {cache_key}")
            return None
        
        # Check if cache is stale
        if self._is_stale(cache_key):
            self.logger.debug(f"Cache stale: {cache_key}")
            return None
        
        try:
            data = pd.read_parquet(cache_file)
            self.logger.debug(f"Cache hit: {cache_key}")
            
            # Update access time
            self.metadata['entries'][cache_key]['last_access'] = datetime.now()
            self._save_metadata()
            
            return data
            
        except Exception as e:
            self.logger.warning(f"Cache read failed for {cache_key}: {e}")
            return None
    
    def set(self, data: pd.DataFrame, tickers: List[str],
            start_date: datetime, end_date: datetime) -> None:
        """
        Store data in cache.
        
        Args:
            data: DataFrame to cache
            tickers: List of tickers
            start_date: Start date
            end_date: End date
        """
        cache_key = self._generate_key(tickers, start_date, end_date)
        cache_file = self.cache_dir / f"{cache_key}.parquet"
        
        try:
            # Write to cache
            data.to_parquet(cache_file, compression=self.compression)
            
            # Update metadata
            file_size = cache_file.stat().st_size
            
            self.metadata['entries'][cache_key] = {
                'tickers': tickers,
                'start_date': start_date,
                'end_date': end_date,
                'created': datetime.now(),
                'last_access': datetime.now(),
                'size_bytes': file_size
            }
            
            self.metadata['total_size_bytes'] = sum(
                entry['size_bytes']
                for entry in self.metadata['entries'].values()
            )
            
            self._save_metadata()
            
            self.logger.debug(f"Cached data: {cache_key} ({file_size / 1024:.1f} KB)")
            
            # Check if we need to cleanup
            self._cleanup_if_needed()
            
        except Exception as e:
            self.logger.error(f"Failed to cache data: {e}")
    
    def _generate_key(self, tickers: List[str], start_date: datetime,
                     end_date: datetime) -> str:
        """Generate unique cache key."""
        # Sort tickers for consistency
        tickers_str = '_'.join(sorted(tickers))
        date_str = f"{start_date.strftime('%Y%m%d')}_{end_date.strftime('%Y%m%d')}"
        key_str = f"{tickers_str}_{date_str}"
        
        # Hash if too long
        if len(key_str) > 200:
            return hashlib.md5(key_str.encode()).hexdigest()
        
        return key_str
    
    def _is_stale(self, cache_key: str) -> bool:
        """Check if cache entry is stale."""
        if cache_key not in self.metadata['entries']:
            return True
        
        entry = self.metadata['entries'][cache_key]
        created = entry.get('created')
        
        if isinstance(created, str):
            created = datetime.fromisoformat(created)
        
        age_days = (datetime.now() - created).days
        
        return age_days > self.max_age_days
    
    def _cleanup_if_needed(self):
        """Clean up old cache entries if size limit exceeded."""
        total_size_gb = self.metadata['total_size_bytes'] / (1024**3)
        
        if total_size_gb <= self.max_cache_size_gb:
            return
        
        self.logger.info(
            f"Cache size {total_size_gb:.2f} GB exceeds limit "
            f"{self.max_cache_size_gb} GB. Cleaning up..."
        )
        
        # Sort entries by last access time
        entries = [
            (key, entry)
            for key, entry in self.metadata['entries'].items()
        ]
        
        entries.sort(
            key=lambda x: x[1].get('last_access', x[1].get('created'))
        )
        
        # Remove oldest entries until under limit
        for cache_key, entry in entries:
            cache_file = self.cache_dir / f"{cache_key}.parquet"
            
            if cache_file.exists():
                cache_file.unlink()
            
            self.metadata['total_size_bytes'] -= entry['size_bytes']
            del self.metadata['entries'][cache_key]
            
            current_size_gb = self.metadata['total_size_bytes'] / (1024**3)
            
            if current_size_gb <= self.max_cache_size_gb * 0.9:  # 90% of limit
                break
        
        self._save_metadata()
        self.logger.info(f"Cache cleanup complete. New size: {current_size_gb:.2f} GB")
    
    def clear_cache(self, tickers: Optional[List[str]] = None,
                   date_range: Optional[Tuple[datetime, datetime]] = None) -> None:
        """
        Clear cache entries.
        
        Args:
            tickers: If provided, clear only these tickers
            date_range: If provided, clear only this date range
        """
        if tickers is None and date_range is None:
            # Clear all
            for cache_file in self.cache_dir.glob("*.parquet"):
                cache_file.unlink()
            
            self.metadata = {
                'entries': {},
                'total_size_bytes': 0
            }
            self._save_metadata()
            
            self.logger.info("Cache cleared completely")
        else:
            # Selective clearing
            to_remove = []
            
            for cache_key, entry in self.metadata['entries'].items():
                should_remove = False
                
                if tickers and any(t in entry['tickers'] for t in tickers):
                    should_remove = True
                
                if date_range:
                    start, end = date_range
                    entry_start = entry['start_date']
                    entry_end = entry['end_date']
                    
                    if isinstance(entry_start, str):
                        entry_start = datetime.fromisoformat(entry_start)
                    if isinstance(entry_end, str):
                        entry_end = datetime.fromisoformat(entry_end)
                    
                    # Check for overlap
                    if not (entry_end < start or entry_start > end):
                        should_remove = True
                
                if should_remove:
                    to_remove.append(cache_key)
            
            for cache_key in to_remove:
                cache_file = self.cache_dir / f"{cache_key}.parquet"
                if cache_file.exists():
                    cache_file.unlink()
                
                self.metadata['total_size_bytes'] -= self.metadata['entries'][cache_key]['size_bytes']
                del self.metadata['entries'][cache_key]
            
            self._save_metadata()
            self.logger.info(f"Removed {len(to_remove)} cache entries")
    
    def get_cache_stats(self) -> Dict:
        """Get cache statistics."""
        total_size_gb = self.metadata['total_size_bytes'] / (1024**3)
        num_entries = len(self.metadata['entries'])
        
        return {
            'num_entries': num_entries,
            'total_size_gb': round(total_size_gb, 2),
            'cache_dir': str(self.cache_dir),
            'max_size_gb': self.max_cache_size_gb,
            'utilization': round(total_size_gb / self.max_cache_size_gb * 100, 1)
        }
