
"""
Data Module - Chunk Generator Component
=========================================

Generates balanced training/testing data chunks for cross-validation.
"""

import numpy as np
import logging
from typing import List, Optional, Tuple


# ============================================================================
# CHUNK GENERATOR
# ============================================================================

class ChunkGenerator:
    """
    Generate balanced training/testing data chunks for cross-validation.
    """
    
    def __init__(self, seed: Optional[int] = None):
        """
        Initialize chunk generator.
        
        Args:
            seed: Random seed for reproducibility
        """
        self.seed = seed
        self.rng = np.random.RandomState(seed)
        self.logger = logging.getLogger(__name__)
    
    def generate_chunks(self, tickers: List[str], stocks_per_chunk: int,
                       train_test_ratio: float) -> Tuple[List[List[str]], List[List[str]]]:
        """
        Generate balanced chunks for cross-validation.
        
        Args:
            tickers: List of ticker symbols
            stocks_per_chunk: Target number of stocks per chunk
            train_test_ratio: Ratio of training to testing data (e.g., 0.8)
            
        Returns:
            (training_chunks, testing_chunks) tuple
            Each chunk is a list of tickers (may contain None for padding)
        """
        if not 0 < train_test_ratio < 1:
            raise ValueError("train_test_ratio must be between 0 and 1")
        
        if stocks_per_chunk < 1:
            raise ValueError("stocks_per_chunk must be at least 1")
        
        # Shuffle tickers
        shuffled_tickers = self.rng.permutation(tickers).tolist()
        
        # Calculate split point
        n_train = int(len(tickers) * train_test_ratio)
        train_tickers = shuffled_tickers[:n_train]
        test_tickers = shuffled_tickers[n_train:]
        
        # Create balanced chunks
        train_chunks = self._create_balanced_chunks(train_tickers, stocks_per_chunk)
        test_chunks = self._create_balanced_chunks(test_tickers, stocks_per_chunk)
        
        self.logger.info(
            f"Generated {len(train_chunks)} training chunks and "
            f"{len(test_chunks)} testing chunks from {len(tickers)} tickers "
            f"(seed={self.seed})"
        )
        
        return train_chunks, test_chunks
    
    def _create_balanced_chunks(self, tickers: List[str],
                               chunk_size: int) -> List[List[str]]:
        """
        Create balanced chunks with padding.
        
        Distributes tickers as evenly as possible across chunks.
        
        Args:
            tickers: List of tickers to chunk
            chunk_size: Target chunk size
            
        Returns:
            List of chunks (lists of tickers, may include None padding)
        """
        if not tickers:
            return []
        
        n_tickers = len(tickers)
        n_chunks = (n_tickers + chunk_size - 1) // chunk_size  # Ceiling division
        
        # Calculate base size and number of larger chunks
        base_size = n_tickers // n_chunks
        n_larger = n_tickers % n_chunks
        
        chunks = []
        idx = 0
        
        for i in range(n_chunks):
            # First n_larger chunks get base_size + 1, rest get base_size
            current_size = base_size + (1 if i < n_larger else 0)
            
            chunk = tickers[idx:idx + current_size]
            
            # Pad with None to reach chunk_size if this is not the last chunk
            # or if we want uniform chunk sizes
            while len(chunk) < chunk_size:
                chunk.append(None)
            
            chunks.append(chunk)
            idx += current_size
        
        return chunks
