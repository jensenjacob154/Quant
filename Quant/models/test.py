

"""
Unit tests for the Model module.
"""

import unittest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

from Quant.config.types import ModelInstanceConfig
from Quant.models.factory import ModelFactory
from Quant.models.implementations.ma_crossover import MovingAverageCrossoverModel
from Quant.models.implementations.random import RandomPredictionModel
from Quant.models.implementations.buy_and_hold import BuyAndHoldModel


class TestModelModule(unittest.TestCase):
    """Unit tests for model module."""
    
    @classmethod
    def setUpClass(cls):
        """Create sample data for testing."""
        dates = pd.date_range('2023-01-01', periods=300)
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
        
        cls.data = pd.concat(data_list, ignore_index=True)
        cls.data = cls.data.set_index(['date', 'ticker'])
    
    def test_moving_average_model_creation(self):
        """Test MA model creation."""
        config = ModelInstanceConfig(
            name='test_ma',
            type='base',
            class_name='MovingAverageCrossoverModel',
            module='models.implementations.ma_crossover',
            lookback_history=100,
            training_history=252,
            retrain_frequency=21,
            parameters={'fast_period': 20, 'slow_period': 50}
        )
        
        model = MovingAverageCrossoverModel(config)
        
        self.assertEqual(model.name, 'test_ma')
        self.assertEqual(model.fast_period, 20)
        self.assertEqual(model.slow_period, 50)
        self.assertFalse(model.is_trained)
    
    def test_model_training(self):
        """Test model training."""
        config = ModelInstanceConfig(
            name='test_model',
            type='base',
            class_name='MovingAverageCrossoverModel',
            module='models.implementations.ma_crossover',
            lookback_history=100,
            training_history=200,
            retrain_frequency=21,
            parameters={'fast_period': 20, 'slow_period': 50}
        )
        
        model = MovingAverageCrossoverModel(config)
        model.train(self.data, datetime(2023, 1, 1), datetime(2023, 8, 1))
        
        self.assertTrue(model.is_trained)
        self.assertIsNotNone(model.training_window_start)
        self.assertIsNotNone(model.training_window_end)
    
    def test_prediction_format(self):
        """Test prediction output format."""
        config = ModelInstanceConfig(
            name='test_model',
            type='base',
            class_name='MovingAverageCrossoverModel',
            module='models.implementations.ma_crossover',
            lookback_history=100,
            training_history=200,
            retrain_frequency=21,
            parameters={'fast_period': 20, 'slow_period': 50}
        )
        
        model = MovingAverageCrossoverModel(config)
        model.train(self.data, datetime(2023, 1, 1), datetime(2023, 8, 1))
        
        predictions = model.predict(self.data, datetime(2023, 9, 1))
        
        # Check format
        self.assertIn('signal', predictions.columns)
        self.assertIn('confidence', predictions.columns)
        self.assertTrue(all(predictions['signal'].isin([-1, 0, 1])))
        self.assertTrue(all((predictions['confidence'] >= 0) & (predictions['confidence'] <= 1)))
    
    def test_random_model_reproducibility(self):
        """Test random model is reproducible with seed."""
        dates = pd.date_range('2023-01-01', periods=10)
        data = pd.DataFrame({
            'date': dates,
            'ticker': 'TEST',
            'close': 100,
            'volume': 1000
        })
        data = data.set_index(['date', 'ticker'])
        
        config = ModelInstanceConfig(
            name='random1',
            type='base',
            class_name='RandomPredictionModel',
            module='models.implementations.random',
            lookback_history=1,
            training_history=1,
            retrain_frequency=365,
            parameters={'random_seed': 42}
        )
        
        model1 = RandomPredictionModel(config)
        model1.train(data, datetime(2023, 1, 1), datetime(2023, 1, 2))
        pred1 = model1.predict(data, datetime(2023, 1, 5))
        
        model2 = RandomPredictionModel(config)
        model2.train(data, datetime(2023, 1, 1), datetime(2023, 1, 2))
        pred2 = model2.predict(data, datetime(2023, 1, 5))
        
        # Should be identical
        pd.testing.assert_frame_equal(pred1, pred2)
    
    def test_buy_and_hold_behavior(self):
        """Test buy-and-hold model behavior."""
        dates = pd.date_range('2023-01-01', periods=10)
        tickers = ['A', 'B', 'C']
        
        data_list = []
        for ticker in tickers:
            df = pd.DataFrame({
                'date': dates,
                'ticker': ticker,
                'close': 100,
                'volume': 1000
            })
            data_list.append(df)
        
        data = pd.concat(data_list)
        data = data.set_index(['date', 'ticker'])
        
        config = ModelInstanceConfig(
            name='bah',
            type='base',
            class_name='BuyAndHoldModel',
            module='models.implementations.buy_and_hold',
            lookback_history=1,
            training_history=1,
            retrain_frequency=365,
            parameters={}
        )
        
        model = BuyAndHoldModel(config)
        model.train(data, datetime(2023, 1, 1), datetime(2023, 1, 2))
        
        # First prediction - should buy all
        pred1 = model.predict(data, datetime(2023, 1, 5))
        self.assertTrue((pred1['signal'] == 1).all())
        
        # Second prediction - should hold all
        pred2 = model.predict(data, datetime(2023, 1, 6))
        self.assertTrue((pred2['signal'] == 0).all())
    
    def test_state_persistence(self):
        """Test model state save/load."""
        import tempfile
        
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pkl') as f:
            save_path = f.name
        
        config = ModelInstanceConfig(
            name='test_model',
            type='base',
            class_name='MovingAverageCrossoverModel',
            module='models.implementations.ma_crossover',
            lookback_history=100,
            training_history=200,
            retrain_frequency=21,
            save_path=save_path,
            parameters={'fast_period': 20, 'slow_period': 50}
        )
        
        model1 = MovingAverageCrossoverModel(config)
        model1.train(self.data, datetime(2023, 1, 1), datetime(2023, 8, 1))
        pred1 = model1.predict(self.data, datetime(2023, 9, 1))
        
        model1.save_state()
        
        # Load into new model
        model2 = MovingAverageCrossoverModel(config)
        model2.load_state()
        pred2 = model2.predict(self.data, datetime(2023, 9, 1))
        
        # Predictions should be identical
        pd.testing.assert_frame_equal(pred1, pred2)
    
    def test_model_factory(self):
        """Test model factory."""
        config = ModelInstanceConfig(
            name='factory_test',
            type='base',
            class_name='MovingAverageCrossoverModel',
            module='models.implementations.ma_crossover',
            lookback_history=100,
            training_history=252,
            retrain_frequency=21,
            parameters={}
        )
        
        # Test all registered models
        for model_type in ModelFactory.list_models():
            model = ModelFactory.create(model_type, config)
            self.assertIsNotNone(model)
    
    def test_automatic_retraining(self):
        """Test automatic retraining."""
        config = ModelInstanceConfig(
            name='retrain_test',
            type='base',
            class_name='MovingAverageCrossoverModel',
            module='models.implementations.ma_crossover',
            lookback_history=50,
            training_history=100,
            retrain_frequency=10,
            parameters={'fast_period': 20, 'slow_period': 50}
        )
        
        model = MovingAverageCrossoverModel(config)
        model.train(self.data, datetime(2023, 1, 1), datetime(2023, 3, 31))
        
        initial_window = model.valid_training_window
        
        # Predict far in future (should trigger retrain)
        model.predict(self.data, datetime(2023, 6, 1), allow_retrain=True)
        
        new_window = model.valid_training_window
        
        # Training window should have updated
        self.assertNotEqual(new_window, initial_window)


if __name__ == '__main__':
    unittest.main()
