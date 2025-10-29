

"""
Example usage of model module.
"""

import numpy as np
import pandas as pd
import logging
import json
from datetime import datetime

from Quant.config.types import ModelInstanceConfig
from Quant.models.factory import ModelFactory
from Quant.models.implementations.ma_crossover import MovingAverageCrossoverModel
from Quant.models.implementations.random import RandomPredictionModel
from Quant.models.implementations.buy_and_hold import BuyAndHoldModel


def create_sample_data():
    """Create sample data for examples."""
    dates = pd.date_range('2023-01-01', '2023-12-31', freq='D')
    tickers = ['AAPL', 'GOOGL', 'MSFT']
    
    data_list = []
    for ticker in tickers:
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
    
    return data


def example_1_ma_crossover():
    """Example 1: Moving Average Crossover Model."""
    print("\n" + "="*70)
    print("Example 1: Moving Average Crossover Model")
    print("="*70)
    
    data = create_sample_data()
    
    ma_config = ModelInstanceConfig(
        name='ma_crossover_20_50',
        type='base',
        class_name='MovingAverageCrossoverModel',
        module='models.implementations.ma_crossover',
        category='trend_following',
        lookback_history=100,
        training_history=252,
        retrain_frequency=21,
        warm_start=False,
        parameters={
            'fast_period': 20,
            'slow_period': 50,
            'ma_type': 'SMA',
            'threshold': 0.02
        }
    )
    
    ma_model = MovingAverageCrossoverModel(ma_config)
    print(f"\nCreated model: {ma_model.name}")
    print(f"Category: {ma_model.model_category}")
    print(f"Parameters: {ma_model.config.parameters}")
    
    # Train the model
    print("\nTraining model...")
    train_start = datetime(2023, 1, 1)
    train_end = datetime(2023, 6, 30)
    
    ma_model.train(data, train_start, train_end)
    print(f"Training complete. Valid window: {ma_model.valid_training_window}")
    
    # Make predictions
    print("\nMaking predictions...")
    pred_date = datetime(2023, 7, 15)
    predictions = ma_model.predict(data, pred_date)
    
    print(f"\nPredictions for {pred_date.date()}:")
    print(predictions)
    
    print("\nSignal distribution:")
    print(predictions['signal'].value_counts())
    
    print("\nConfidence statistics:")
    print(predictions['confidence'].describe())


def example_2_random_baseline():
    """Example 2: Random Prediction Model (Baseline)."""
    print("\n" + "="*70)
    print("Example 2: Random Prediction Model (Baseline)")
    print("="*70)
    
    data = create_sample_data()
    
    random_config = ModelInstanceConfig(
        name='random_baseline',
        type='base',
        class_name='RandomPredictionModel',
        module='models.implementations.random',
        category='baseline',
        lookback_history=1,
        training_history=1,
        retrain_frequency=365,
        parameters={
            'buy_prob': 0.3,
            'sell_prob': 0.3,
            'hold_prob': 0.4,
            'random_seed': 42
        }
    )
    
    random_model = RandomPredictionModel(random_config)
    print(f"\nCreated model: {random_model.name}")
    print(f"Category: {random_model.model_category}")
    
    # Train
    train_start = datetime(2023, 1, 1)
    train_end = datetime(2023, 6, 30)
    random_model.train(data, train_start, train_end)
    
    # Make predictions
    pred_date = datetime(2023, 7, 15)
    predictions_random = random_model.predict(data, pred_date)
    
    print(f"\nRandom predictions for {pred_date.date()}:")
    print(predictions_random)
    
    print("\nSignal distribution:")
    print(predictions_random['signal'].value_counts())


def example_3_buy_and_hold():
    """Example 3: Buy-and-Hold Model (Baseline)."""
    print("\n" + "="*70)
    print("Example 3: Buy-and-Hold Model (Baseline)")
    print("="*70)
    
    data = create_sample_data()
    
    bah_config = ModelInstanceConfig(
        name='buy_and_hold',
        type='base',
        class_name='BuyAndHoldModel',
        module='models.implementations.buy_and_hold',
        category='baseline',
        lookback_history=1,
        training_history=1,
        retrain_frequency=365,
        parameters={
            'initial_buy_confidence': 1.0,
            'hold_confidence': 0.5
        }
    )
    
    bah_model = BuyAndHoldModel(bah_config)
    print(f"\nCreated model: {bah_model.name}")
    print(f"Category: {bah_model.model_category}")
    
    # Train
    train_start = datetime(2023, 1, 1)
    train_end = datetime(2023, 6, 30)
    bah_model.train(data, train_start, train_end)
    
    # Make predictions on multiple dates
    print("\nBuy-and-Hold predictions over time:")
    
    test_dates = [
        datetime(2023, 7, 1),
        datetime(2023, 7, 2),
        datetime(2023, 7, 3)
    ]
    
    for test_date in test_dates:
        preds = bah_model.predict(data, test_date)
        buy_count = (preds['signal'] == 1).sum()
        hold_count = (preds['signal'] == 0).sum()
        print(f"\n{test_date.date()}: {buy_count} buys, {hold_count} holds")
        print(preds)


def example_4_model_comparison():
    """Example 4: Model Comparison."""
    print("\n" + "="*70)
    print("Example 4: Model Comparison")
    print("="*70)
    
    data = create_sample_data()
    
    # Create models
    ma_config = ModelInstanceConfig(
        name='ma_crossover',
        type='base',
        class_name='MovingAverageCrossoverModel',
        module='models.implementations.ma_crossover',
        lookback_history=100,
        training_history=252,
        retrain_frequency=21,
        parameters={'fast_period': 20, 'slow_period': 50}
    )
    ma_model = MovingAverageCrossoverModel(ma_config)
    
    random_config = ModelInstanceConfig(
        name='random',
        type='base',
        class_name='RandomPredictionModel',
        module='models.implementations.random',
        lookback_history=1,
        training_history=1,
        retrain_frequency=365,
        parameters={'random_seed': 42}
    )
    random_model = RandomPredictionModel(random_config)
    
    bah_config = ModelInstanceConfig(
        name='buy_and_hold',
        type='base',
        class_name='BuyAndHoldModel',
        module='models.implementations.buy_and_hold',
        lookback_history=1,
        training_history=1,
        retrain_frequency=365,
        parameters={}
    )
    bah_model = BuyAndHoldModel(bah_config)
    
    models = {
        'MA Crossover': ma_model,
        'Random': random_model,
        'Buy-and-Hold': bah_model
    }
    
    # Train all models
    train_start = datetime(2023, 1, 1)
    train_end = datetime(2023, 6, 30)
    
    for model in models.values():
        model.train(data, train_start, train_end)
    
    comparison_date = datetime(2023, 8, 1)
    
    print(f"\nComparing models for {comparison_date.date()}:\n")
    
    comparison_results = []
    
    for model_name, model in models.items():
        preds = model.predict(data, comparison_date)
        
        result = {
            'Model': model_name,
            'Buy Signals': (preds['signal'] == 1).sum(),
            'Sell Signals': (preds['signal'] == -1).sum(),
            'Hold Signals': (preds['signal'] == 0).sum(),
            'Avg Confidence': preds['confidence'].mean()
        }
        
        comparison_results.append(result)
    
    comparison_df = pd.DataFrame(comparison_results)
    print(comparison_df.to_string(index=False))


def example_5_model_factory():
    """Example 5: Model Factory."""
    print("\n" + "="*70)
    print("Example 5: Model Factory")
    print("="*70)
    
    print("\nAvailable model types:")
    for model_type in ModelFactory.list_models():
        print(f"  - {model_type}")
    
    # Create model using factory
    print("\nCreating model using factory...")
    factory_config = ModelInstanceConfig(
        name='factory_ma_model',
        type='base',
        class_name='MovingAverageCrossoverModel',
        module='models.implementations.ma_crossover',
        lookback_history=100,
        training_history=252,
        retrain_frequency=21,
        parameters={
            'fast_period': 10,
            'slow_period': 30
        }
    )
    
    factory_model = ModelFactory.create('MovingAverageCrossover', factory_config)
    print(f"Created: {factory_model.name}")
    print(f"Type: {type(factory_model).__name__}")


def main():
    """Run all examples."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    print("="*70)
    print("MODEL MODULE - EXAMPLE USAGE")
    print("="*70)
    
    example_1_ma_crossover()
    example_2_random_baseline()
    example_3_buy_and_hold()
    example_4_model_comparison()
    example_5_model_factory()
    
    print("\n" + "="*70)
    print("EXAMPLES COMPLETE")
    print("="*70)


if __name__ == "__main__":
    main()
