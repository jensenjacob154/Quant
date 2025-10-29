"""
Complete Example: Lazy Feature Computation with DataConfig
===========================================================

Demonstrates the integrated workflow with DataConfig and LazyFeatureDataFrame.
"""

import logging
import numpy as np
import pandas as pd
from datetime import datetime
from typing import List, Union

# Import components
from Quant.config.types import DataConfig, ModelInstanceConfig
from Quant.data.module import DataModule
from Quant.data.lazy_data import LazyDataFrame
from Quant.feature_engine import FeatureEngine
from Quant.models.base import BaseModel


# ============================================================================
# EXAMPLE MODEL WITH DYNAMIC FEATURE REQUIREMENTS
# ============================================================================

class DynamicFeatureModel(BaseModel):
    """
    Example model that changes feature requirements based on parameters.
    
    This demonstrates how lazy computation handles dynamic feature needs
    during hyperparameter tuning.
    """
    
    def __init__(self, config: ModelInstanceConfig):
        super().__init__(config)
        
        # Extract parameters
        self.use_momentum = config.parameters.get('use_momentum', True)
        self.use_volatility = config.parameters.get('use_volatility', True)
        self.sma_period = config.parameters.get('sma_period', 20)
        self.rsi_period = config.parameters.get('rsi_period', 14)
    
    def get_required_features(self) -> List[str]:
        """
        Dynamically determine required features based on parameters.
        
        This is called automatically by the base class before training/prediction.
        """
        features = ['close', 'volume']  # Always needed
        
        # Add trend features
        features.append(f'SMA_{self.sma_period}')
        
        # Conditionally add momentum features
        if self.use_momentum:
            features.extend([
                f'RSI_{self.rsi_period}',
                'ROC_20',
                'MACD'
            ])
        
        # Conditionally add volatility features
        if self.use_volatility:
            features.extend([
                'Volatility_20',
                'ATR_14',
                f'BB_upper_{self.sma_period}',
                f'BB_lower_{self.sma_period}'
            ])
        
        return features
    
    def _train_implementation(self, data: LazyDataFrame,
                            start_date: datetime, end_date: datetime) -> None:
        """Training implementation."""
        self.logger.info(f"Training with features: {self.get_required_features()}")
        
        
        # Filter to training window
        mask = (data.index.get_level_values(0) >= start_date) & \
               (data.index.get_level_values(0) <= end_date)
        train_data = data[mask].to_pandas()
        
        # Simple training logic (just store means for demo)
        self.feature_means = train_data.mean().to_dict()
        
        self.logger.info(f"Trained on {len(train_data)} samples")
    
    def _predict_implementation(self, data: LazyDataFrame,
                               date: datetime) -> pd.DataFrame:
        """Prediction implementation."""
        
        # Get data for prediction date
        date_mask = data.index.get_level_values(0) == date
        pred_data = data[date_mask]
        
        if len(pred_data) == 0:
            raise ValueError(f"No data available for date {date}")
        
        # Simple prediction logic (compare to training means)
        signals = []
        confidences = []
        
        for ticker in pred_data.index.get_level_values('ticker').unique():
            ticker_data = pred_data.loc[(date, ticker)]
            
            # Generate signal based on features vs. training means
            sma_col = f'SMA_{self.sma_period}'
            if ticker_data['close'] > ticker_data[sma_col]:
                signal = 1
                confidence = 0.7
            else:
                signal = -1
                confidence = 0.6
            
            signals.append(signal)
            confidences.append(confidence)
        
        result = pd.DataFrame({
            'ticker': pred_data.index.get_level_values('ticker').unique(),
            'signal': signals,
            'confidence': confidences
        })
        
        return result
    
    def get_hyperparameter_space(self) -> dict:
        """Define hyperparameter search space."""
        return {
            'use_momentum': {'type': 'categorical', 'values': [True, False]},
            'use_volatility': {'type': 'categorical', 'values': [True, False]},
            'sma_period': {'type': 'int', 'range': [10, 50]},
            'rsi_period': {'type': 'int', 'range': [10, 28]}
        }
    
    def _get_model_state(self) -> dict:
        """Get model state for serialization."""
        return {'feature_means': self.feature_means}
    
    def _set_model_state(self, state: dict) -> None:
        """Set model state from serialization."""
        self.feature_means = state['feature_means']


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

def main():
    """Demonstrate the complete lazy feature workflow."""
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    print("="*70)
    print("Lazy Feature Computation with DataConfig")
    print("="*70)
    
    # ========================================================================
    # Step 1: Create DataConfig
    # ========================================================================
    
    print("\n1. Creating DataConfig...")
    
    data_config = DataConfig(
        schema_type='data',
        sources={
            'primary': {
                'provider': 'yfinance'
            }
        },
        cache={
            'enabled': True,
            'cache_dir': 'data/cache',
            'compression': 'gzip',
            'max_age_days': 1
        },
        universe={
            'tickers': ['AAPL', 'GOOGL', 'MSFT']
        },
        date_ranges={
            'train': {
                'start': '2022-01-01',
                'end': '2023-12-31'
            }
        },
        features={
            'base': ['close', 'volume'],
            'technical': []  # Will be computed lazily
        },
        quality_checks={
            'remove_zero_volume': True,
            'remove_zero_price': True,
            'fill_method': 'forward'
        },
        cross_validation={
            'stocks_per_chunk': 2,
            'train_test_ratio': 0.8
        },
        performance={
            'rate_limit': 2000,
            'retry_attempts': 3
        }
    )
    
    print(f"✓ DataConfig created for {len(data_config.universe['tickers'])} tickers")
    
    # ========================================================================
    # Step 2: Initialize Components
    # ========================================================================
    
    print("\n2. Initializing components...")
    
    # Feature engine
    feature_engine = FeatureEngine()
    
    # Data module with feature engine
    data_module = DataModule(data_config, feature_engine=feature_engine)
    
    print(f"✓ Feature engine has {len(feature_engine.list_available_features())} features")
    print(f"✓ Data module initialized")
    
    # ========================================================================
    # Step 3: Fetch Data in Lazy Mode
    # ========================================================================
    
    print("\n3. Fetching data with lazy feature computation...")
    
    lazy_data = data_module.fetch()
    
    print(f"✓ Fetched lazy data: {lazy_data.shape}")
    print(f"✓ Base columns: {list(lazy_data.base_columns)}")
    print(f"✓ Computed features: {len(lazy_data.computed_features)}")
    
    # ========================================================================
    # Step 4: Create Model with Different Hyperparameters
    # ========================================================================
    
    print("\n4. Testing models with different feature requirements...")
    
    # Model 1: Uses momentum but not volatility
    config1 = ModelInstanceConfig(
        name='model_momentum_only',
        type='base',
        category='trend_following',
        class_name='DynamicFeatureModel',
        module='examples',
        parameters={
            'use_momentum': True,
            'use_volatility': False,
            'sma_period': 20,
            'rsi_period': 14
        }
    )
    
    model1 = DynamicFeatureModel(config1)
    required1 = model1.get_required_features()
    print(f"\nModel 1 requires: {required1}")
    
    # Model 2: Uses volatility but not momentum
    config2 = ModelInstanceConfig(
        name='model_volatility_only',
        type='base',
        category='trend_following',
        class_name='DynamicFeatureModel',
        module='examples',
        parameters={
            'use_momentum': False,
            'use_volatility': True,
            'sma_period': 30,
            'rsi_period': 14
        }
    )
    
    model2 = DynamicFeatureModel(config2)
    required2 = model2.get_required_features()
    print(f"Model 2 requires: {required2}")
    
    # Model 3: Uses both with different periods
    config3 = ModelInstanceConfig(
        name='model_both_features',
        type='base',
        category='trend_following',
        class_name='DynamicFeatureModel',
        module='examples',
        parameters={
            'use_momentum': True,
            'use_volatility': True,
            'sma_period': 50,
            'rsi_period': 28
        }
    )
    
    model3 = DynamicFeatureModel(config3)
    required3 = model3.get_required_features()
    print(f"Model 3 requires: {required3}")
    
    # ========================================================================
    # Step 5: Train Models (Features Computed On-Demand)
    # ========================================================================
    
    print("\n5. Training models (features computed lazily)...")
    
    train_start = datetime(2023, 1, 1)
    train_end = datetime(2023, 6, 30)
    
    print(f"\nComputed features before training: {len(lazy_data.computed_features)}")
    
    # Train model 1
    print(f"\nTraining {model1.name}...")
    model1.train(lazy_data, train_start, train_end)
    print(f"✓ Trained successfully")
    print(f"  Computed features now: {len(lazy_data.computed_features)}")
    
    # Train model 2
    print(f"\nTraining {model2.name}...")
    model2.train(lazy_data, train_start, train_end)
    print(f"✓ Trained successfully")
    print(f"  Computed features now: {len(lazy_data.computed_features)}")
    
    # Train model 3
    print(f"\nTraining {model3.name}...")
    model3.train(lazy_data, train_start, train_end)
    print(f"✓ Trained successfully")
    print(f"  Computed features now: {len(lazy_data.computed_features)}")
    
    # ========================================================================
    # Step 6: Make Predictions
    # ========================================================================
    
    print("\n6. Making predictions...")
    
    pred_date = datetime(2023, 7, 10)
    
    pred1 = model1.predict(lazy_data, pred_date, allow_retrain=False)
    print(f"\n{model1.name} predictions:")
    print(pred1)
    
    pred2 = model2.predict(lazy_data, pred_date, allow_retrain=False)
    print(f"\n{model2.name} predictions:")
    print(pred2)
    
    pred3 = model3.predict(lazy_data, pred_date, allow_retrain=False)
    print(f"\n{model3.name} predictions:")
    print(pred3)
    
    # ========================================================================
    # Step 7: Show Feature Computation Summary
    # ========================================================================
    
    print("\n7. Feature Computation Summary:")
    print("="*70)
    
    print(f"\nTotal features computed: {len(lazy_data.computed_features)}")
    print(f"All computed features: {sorted(lazy_data.computed_features)}")
    
    print("\nFeature computation was lazy:")
    print("  • Features only computed when requested by models")
    print("  • Each feature computed once and cached")
    print("  • Different models requested different features")
    print("  • No need to pre-specify all features upfront")
    
    # ========================================================================
    # Step 8: Demonstrate Hyperparameter Tuning Scenario
    # ========================================================================
    
    print("\n8. Simulating Hyperparameter Tuning:")
    print("="*70)
    
    print("\nTrying different SMA periods (10, 20, 30, 50)...")
    
    for sma_period in [10, 20, 30, 50]:
        config = ModelInstanceConfig(
            name=f'model_sma_{sma_period}',
            type='base',
            category='trend_following',
            class_name='DynamicFeatureModel',
            module='examples',
            parameters={
                'use_momentum': True,
                'use_volatility': False,
                'sma_period': sma_period,
                'rsi_period': 14
            }
        )
        
        model = DynamicFeatureModel(config)
        
        # The model will automatically request SMA_{sma_period}
        # LazyFeatureDataFrame will compute it if not already cached
        print(f"\nTrying SMA_{sma_period}...")
        print(f"  Features before: {len(lazy_data.computed_features)}")
        
        model.train(lazy_data, train_start, train_end)
        
        print(f"  Features after: {len(lazy_data.computed_features)}")
        print(f"  ✓ Training successful")
    
    print("\nAll SMA variants trained!")
    print(f"Total features now: {len(lazy_data.computed_features)}")
    
    # ========================================================================
    # Benefits Summary
    # ========================================================================
    
    print("\n" + "="*70)
    print("Benefits of Lazy Feature Computation:")
    print("="*70)
    
    print("""
1. Dynamic Feature Requirements:
   • Models can change features based on hyperparameters
   • No need to anticipate all possible features upfront
   
2. Efficient Computation:
   • Features computed only when needed
   • Computed features cached for reuse
   • Multiple models share computed features
   
3. Hyperparameter Tuning:
   • Different parameter values = different features
   • System handles this automatically
   • No manual feature list management
   
4. Memory Efficient:
   • Don't compute unused features
   • Reduces memory footprint for large feature spaces
   
5. Clean Model Code:
   • Models declare what they need via get_required_features()
   • Base class handles feature availability
   • No feature management in model implementation
    """)


if __name__ == '__main__':
    main()
