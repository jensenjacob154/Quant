"""
Updated Comprehensive Integration Test
=======================================

Now includes automatic feature collection from all models
and passes them to data.fetch() to ensure FeatureEngine
computes all required features.
"""

import numpy as np
import pandas as pd
import logging
from datetime import datetime, timedelta
from pathlib import Path
import shutil
import sys
import time

# Framework imports
from Quant.config.manager import ConfigManager
from Quant.config.types import ModelInstanceConfig
from Quant.data.module import DataModule
from Quant.feature_engine import FeatureEngine
from Quant.models.implementations.ma_crossover import MovingAverageCrossoverModel
from Quant.models.implementations.random import RandomPredictionModel
from Quant.models.implementations.buy_and_hold import BuyAndHoldModel
from Quant.models.implementations.macd import MACDModel
from Quant.models.implementations.breakout import BreakoutModel
from Quant.model_engine import ModelEngine
from Quant.backtest import Backtester, create_backtest_config
from Quant.metrics import MetricsCalculator
from Quant.visualizer import (
    create_backtest_dashboard,
    compare_models,
    PortfolioVisualizer,
    TradeVisualizer,
    ModelComparisonVisualizer
)


class ComprehensiveFrameworkTest:
    """
    Comprehensive integration test suite with automatic feature collection.
    """
    
    def __init__(self, test_dir: str = "comprehensive_test_output"):
        """Initialize test suite"""
        self.test_dir = Path(test_dir)
        self.logger = self._setup_logging()
        
        # Test parameters
        self.tickers = ['AAPL', 'GOOGL', 'MSFT', 'AMZN', 'TSLA',
                       'JPM', 'V', 'WMT', 'NVDA', 'META']
        self.start_date = datetime(2023, 1, 1)
        self.end_date = datetime(2024, 12, 31)
        self.train_end = datetime(2024, 6, 30)
        self.test_start = datetime(2024, 7, 1)
        
        # Results storage
        self.results = {}
        self.data = None
        self.models = {}
        self.engine = None
        self.feature_engine = None
        
        self.logger.info("=" * 80)
        self.logger.info("COMPREHENSIVE FRAMEWORK INTEGRATION TEST")
        self.logger.info("With Automatic Feature Collection")
        self.logger.info("=" * 80)
    
    def _setup_logging(self) -> logging.Logger:
        """Configure logging"""
        self.test_dir.mkdir(parents=True, exist_ok=True)
        
        logger = logging.getLogger("IntegrationTest")
        logger.setLevel(logging.INFO)
        
        fh = logging.FileHandler(self.test_dir / "test.log")
        fh.setLevel(logging.DEBUG)
        
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        fh.setFormatter(formatter)
        ch.setFormatter(formatter)
        
        logger.addHandler(fh)
        logger.addHandler(ch)
        
        return logger
    
    def _collect_required_features(self) -> list:
        """
        Collect all required features from all models.
        
        Returns:
            List of unique feature names needed by all models
        """
        self.logger.info("   Collecting required features from models...")
        
        all_features = set()
        
        for model_name, model in self.models.items():
            features = model.get_required_features()
            self.logger.info(f"  {model_name:25s}: {len(features)} features")
            self.logger.debug(f"    Features: {features}")
            all_features.update(features)
        
        # Convert to sorted list
        feature_list = sorted(list(all_features))
        
        self.logger.info(f"   Total unique features needed: {len(feature_list)}")
        self.logger.info(f"   Features: {feature_list}")
        
        return feature_list
    
    def run_all_tests(self):
        """Execute complete test suite"""
        try:
            self.logger.info("\n" + "=" * 80)
            self.logger.info("Starting Comprehensive Integration Test")
            self.logger.info("=" * 80)
            
            # Test 1: Configuration Management
            self.test_configuration_management()
            
            # Test 2: Model Creation (do this BEFORE data fetch)
            self.test_model_creation()
            
            # Test 3: Data Module (now with required features)
            self.test_data_module()
            
            # Test 4: Model Training
            self.test_model_training()
            
            # Test 5: Model Engine Orchestration
            self.test_model_engine()
            
            # Test 6: Backtesting
            self.test_backtesting()
            
            # Test 7: Metrics Calculation
            self.test_metrics_calculation()
            
            # Test 8: Model Comparison
            self.test_model_comparison()
            
            # Test 9: Visualization Generation
            self.test_visualization()
            
            # Test 10: Results Export
            self.test_results_export()
            
            # Final Summary
            self.print_summary()
            
            self.logger.info("\n" + "=" * 80)
            self.logger.info("   ALL TESTS COMPLETED SUCCESSFULLY")
            self.logger.info("=" * 80)
            
            return True
            
        except Exception as e:
            self.logger.error(f"\n   TEST FAILED: {str(e)}", exc_info=True)
            return False
    
    def test_configuration_management(self):
        """Test 1: Configuration Management"""
        self.logger.info("\n" + "=" * 80)
        self.logger.info("TEST 1: Configuration Management")
        self.logger.info("=" * 80)
        
        config_dir = self.test_dir / "configs"
        config_dir.mkdir(exist_ok=True)
        
        config_manager = ConfigManager(str(config_dir))
        
        self.logger.info("   Creating model configurations...")
        
        model_configs = {
            'ma_fast': {
                'schema_type': 'model',
                'name': 'ma_fast',
                'version': '1.0.0',
                'description': 'Fast MA Crossover Strategy',
                'type': 'base',
                'category': 'trend_following',
                'class_name': 'MovingAverageCrossoverModel',
                'module': 'models.implementations.ma_crossover',
                'lookback_history': 100,
                'training_history': 252,
                'retrain_frequency': 21,
                'parameters': {
                    'fast_period': 10,
                    'slow_period': 30,
                    'ma_type': 'EMA',
                    'threshold': 0.02
                },
                'required_features': ['close', 'volume'],
                'auxiliary_dependencies': [],
                'settings': {}
            },
            'macd_standard': {
                'schema_type': 'model',
                'name': 'macd_standard',
                'version': '1.0.0',
                'description': 'Standard MACD Strategy',
                'type': 'base',
                'category': 'trend_following',
                'class_name': 'MACDModel',
                'module': 'models.implementations.macd',
                'lookback_history': 100,
                'training_history': 252,
                'retrain_frequency': 21,
                'parameters': {
                    'fast_period': 12,
                    'slow_period': 26,
                    'signal_period': 9,
                    'require_histogram_confirmation': True,
                    'use_adaptive_threshold': True
                },
                'required_features': ['close', 'volume'],
                'auxiliary_dependencies': [],
                'settings': {}
            },
            'breakout_donchian': {
                'schema_type': 'model',
                'name': 'breakout_donchian',
                'version': '1.0.0',
                'description': 'Donchian Channel Breakout',
                'type': 'base',
                'category': 'trend_following',
                'class_name': 'BreakoutModel',
                'module': 'models.implementations.breakout',
                'lookback_history': 100,
                'training_history': 252,
                'retrain_frequency': 21,
                'parameters': {
                    'lookback_period': 20,
                    'breakout_method': 'donchian',
                    'require_volume_confirmation': True,
                    'use_atr_threshold': True
                },
                'required_features': ['open', 'high', 'low', 'close', 'volume'],
                'auxiliary_dependencies': [],
                'settings': {}
            }
        }
        
        for name, config in model_configs.items():
            config_manager.save_config(config, f"models/{name}.yaml")
            self.logger.info(f"   Saved config: {name}")
        
        self.logger.info("\n   Configuration Management Test Complete")
    
    def test_model_creation(self):
        """Test 2: Model Creation (without training)"""
        self.logger.info("\n" + "=" * 80)
        self.logger.info("TEST 2: Model Creation")
        self.logger.info("=" * 80)
        
        self.logger.info("\nðŸ¤– Creating model instances...")
        
        model_specs = [
            ('ma_fast', MovingAverageCrossoverModel, {
                'fast_period': 10, 'slow_period': 30, 'ma_type': 'EMA'
            }),
            ('ma_slow', MovingAverageCrossoverModel, {
                'fast_period': 50, 'slow_period': 200, 'ma_type': 'SMA'
            }),
            ('macd_standard', MACDModel, {
                'fast_period': 12,
                'slow_period': 26,
                'signal_period': 9,
                'require_histogram_confirmation': True,
                'use_adaptive_threshold': True
            }),
            ('macd_aggressive', MACDModel, {
                'fast_period': 8,
                'slow_period': 20,
                'signal_period': 7,
                'require_histogram_confirmation': False,
                'use_divergence': True
            }),
            ('breakout_donchian', BreakoutModel, {
                'lookback_period': 20,
                'breakout_method': 'donchian',
                'require_volume_confirmation': True,
                'use_atr_threshold': True
            }),
            ('breakout_bollinger', BreakoutModel, {
                'lookback_period': 20,
                'breakout_method': 'bollinger',
                'require_volume_confirmation': True,
                'require_volatility_expansion': True,
                'bb_period': 20,
                'bb_std': 2.0
            }),
            ('random', RandomPredictionModel, {
                'random_seed': 42, 'buy_prob': 0.3, 'sell_prob': 0.3
            }),
            ('buy_hold', BuyAndHoldModel, {
                'initial_buy_confidence': 1.0
            })
        ]
        
        for name, model_class, params in model_specs:
            config = ModelInstanceConfig(
                name=name,
                type='base',
                class_name=model_class.__name__,
                module=model_class.__module__,
                lookback_history=100 if 'ma' in name or 'macd' in name or 'breakout' in name else 1,
                training_history=252 if 'ma' in name or 'macd' in name or 'breakout' in name else 1,
                retrain_frequency=21 if 'ma' in name or 'macd' in name or 'breakout' in name else 365,
                parameters=params
            )
            
            model = model_class(config)
            self.models[name] = model
            self.logger.info(f"    Created model: {name}")
        
        self.logger.info("   Model Creation Test Complete")
    
    def test_data_module(self):
        """Test 3: Data Module with Feature Collection"""
        self.logger.info("\n" + "=" * 80)
        self.logger.info("TEST 3: Data Module with Feature Collection")
        self.logger.info("=" * 80)
        
        # Test 3a: Initialize feature engine
        self.logger.info("   Initializing feature engine...")
        
        feature_config = {
            'cache_features': True,
            'lazy_computation': True
        }
        
        self.feature_engine = FeatureEngine(feature_config)
        self.logger.info("   Feature engine initialized")
        
        # Test 3b: Initialize data module
        self.logger.info("   Initializing data module...")
        
        data_config = {
            'fetcher': {
                'source': 'yfinance',
                'rate_limit': 2000,
                'retry_attempts': 3
            },
            'cache_dir': str(self.test_dir / 'data_cache'),
            'cache': {
                'compression': 'gzip',
                'max_age_days': 1,
                'max_cache_size_gb': 5
            },
            'quality_checks': {
                'remove_zero_volume': True,
                'remove_zero_price': True,
                'fill_method': 'forward',
                'max_missing_pct': 0.05
            }
        }
        
        data_module = DataModule(data_config)
        data_module.feature_engine = self.feature_engine
        self.logger.info("    Data module initialized")
        
        # Test 3c: Collect required features from models
        required_features = self._collect_required_features()
        
        # Test 3d: Fetch data with required features
        self.logger.info(f"   Fetching data for {len(self.tickers)} tickers...")
        self.logger.info(f"   Date range: {self.start_date.date()} to {self.end_date.date()}")
        self.logger.info(f"   With {len(required_features)} features")
        
        start_time = time.time()
        
        self.data = data_module.fetch(
            tickers=self.tickers,
            start_date=self.start_date,
            end_date=self.end_date,
            features=required_features
        )
        
        fetch_time = time.time() - start_time
        
        self.logger.info(f"   Data fetched in {fetch_time:.2f}s")
        self.logger.info(f"   Shape: {self.data.shape}")
        self.logger.info(f"   Columns: {self.data.columns.tolist()}")
        
        # Test 3e: Validate all required features present
        self.logger.info("   Validating required features...")
        
        missing_features = [f for f in required_features if f not in self.data.columns]
        
        if missing_features:
            self.logger.error(f"   Missing features: {missing_features}")
            raise ValueError(f"Missing required features: {missing_features}")
        else:
            self.logger.info(f"   All {len(required_features)} required features present")
        
        # Test 3f: Validate data quality
        self.logger.info("   Validating data quality...")
        
        is_valid, errors = data_module.validate_data(self.data)
        
        if is_valid:
            self.logger.info("    Data validation passed")
        else:
            self.logger.warning(f"     Data validation warnings: {len(errors)}")
            for error in errors[:5]:
                self.logger.warning(f"    - {error}")
        
        # Test 3g: Feature statistics
        self.logger.info("   Feature statistics:")
        
        # Count base columns vs computed features
        base_cols = ['open', 'high', 'low', 'close', 'volume', 'adj_close']
        computed_features = [c for c in self.data.columns if c not in base_cols]
        
        self.logger.info(f"  Base columns: {len([c for c in base_cols if c in self.data.columns])}")
        self.logger.info(f"  Computed features: {len(computed_features)}")
        
        if computed_features:
            self.logger.info(f"  Feature list: {computed_features}")
        
        self.logger.info("   Data Module Test Complete")
    
    def test_model_training(self):
        """Test 4: Model Training"""
        self.logger.info("\n" + "=" * 80)
        self.logger.info("TEST 4: Model Training")
        self.logger.info("=" * 80)
        
        self.logger.info(f"   Training models...")
        self.logger.info(f"   Training period: {self.start_date.date()} to {self.train_end.date()}")
        
        for name, model in self.models.items():
            self.logger.info(f"\n  Training: {name}")
            
            # Verify required features before training
            required = model.get_required_features()
            missing = [f for f in required if f not in self.data.columns]
            
            if missing:
                self.logger.error(f"     Missing features for {name}: {missing}")
                raise ValueError(f"Cannot train {name}: missing features {missing}")
            
            start_time = time.time()
            
            try:
                model.train(self.data, self.start_date, self.train_end)
                train_time = time.time() - start_time
                
                self.logger.info(f"     Trained in {train_time:.2f}s")
                self.logger.info(f"     Training window: {model.valid_training_window}")
                
            except Exception as e:
                self.logger.error(f"    Training failed: {e}")
                raise
        
        # Test predictions
        self.logger.info(f"   Testing predictions...")
        
        test_date = self.test_start
        
        for name, model in self.models.items():
            try:
                predictions = model.predict(self.data, test_date, allow_retrain=False)
                
                if not predictions.empty:
                    buy_signals = (predictions['signal'] == 1).sum()
                    sell_signals = (predictions['signal'] == -1).sum()
                    hold_signals = (predictions['signal'] == 0).sum()
                    avg_conf = predictions['confidence'].mean()
                    
                    self.logger.info(f"\n  {name}:")
                    self.logger.info(f"    Buy: {buy_signals}, Sell: {sell_signals}, Hold: {hold_signals}")
                    self.logger.info(f"    Avg Confidence: {avg_conf:.3f}")
                    
            except Exception as e:
                self.logger.error(f"     Prediction failed for {name}: {e}")
                raise
        
        self.logger.info("   Model Training Test Complete")
    
    def test_model_engine(self):
        """Test 5: Model Engine Orchestration"""
        self.logger.info("\n" + "=" * 80)
        self.logger.info("TEST 5: Model Engine Orchestration")
        self.logger.info("=" * 80)
        
        self.logger.info("   Creating model engine...")
        
        engine_config = {
            'cache_predictions': True,
            'prediction_cache_size': 100,
            'parallel_models': False
        }
        
        self.engine = ModelEngine(engine_config)
        
        for name, model in self.models.items():
            self.engine.add_model(name, model, dependencies=[])
            self.logger.info(f"   Added model: {name}")
        
        exec_order = self.engine.get_execution_order()
        self.logger.info(f"   Execution order: {'  '.join(exec_order)}")
        
        # Engine should use already-trained models
        self.logger.info(f"   Generating coordinated predictions...")
        
        test_date = self.test_start
        all_predictions = self.engine.predict(self.data, test_date, allow_retrain=False)
        
        self.logger.info(f"\n  Predictions summary:")
        for model_name, preds in all_predictions.items():
            if not preds.empty:
                buy = (preds['signal'] == 1).sum()
                sell = (preds['signal'] == -1).sum()
                hold = (preds['signal'] == 0).sum()
                self.logger.info(f"    {model_name}: {len(preds)} predictions (B:{buy}, S:{sell}, H:{hold})")
        
        self.logger.info("   Model Engine Test Complete")
    
    def test_backtesting(self):
        """Test 6: Backtesting"""
        self.logger.info("\n" + "=" * 80)
        self.logger.info("TEST 6: Backtesting")
        self.logger.info("=" * 80)
        
        self.logger.info("   Creating backtest configuration...")
        
        config = create_backtest_config(
            initial_capital=100000,
            commission_rate=0.001,
            slippage_rate=0.0005,
            position_sizing="equal_weight",
            max_positions=8,
            long_only=True
        )
        
        backtester = Backtester(config)
        self.logger.info("   Backtester initialized")
        
        self.logger.info(f"   Running backtests...")
        self.logger.info(f"   Test period: {self.test_start.date()} to {self.end_date.date()}")
        
        for model_name, model in self.models.items():
            self.logger.info(f"\n  Backtesting: {model_name}")
            
            start_time = time.time()
            result = backtester.run(
                model=model,
                data=self.data,
                start_date=self.test_start,
                end_date=self.end_date
            )
            backtest_time = time.time() - start_time
            
            self.results[model_name] = result
            
            metrics = result.get_metrics([
                'total_return', 'sharpe_ratio', 'max_drawdown',
                'win_rate', 'num_trades'
            ])
            
            self.logger.info(f"    Completed in {backtest_time:.2f}s")
            self.logger.info(f"    Return: {metrics['total_return']*100:.2f}%")
            self.logger.info(f"    Sharpe: {metrics['sharpe_ratio']:.2f}")
            self.logger.info(f"    Max DD: {metrics['max_drawdown']*100:.2f}%")
            self.logger.info(f"    Trades: {int(metrics['num_trades'])}")
        
        self.logger.info("   Backtesting Test Complete")
    
    def test_metrics_calculation(self):
        """Test 7: Metrics Calculation"""
        self.logger.info("\n" + "=" * 80)
        self.logger.info("TEST 7: Metrics Calculation")
        self.logger.info("=" * 80)
        
        self.logger.info("   Calculating comprehensive metrics...")
        
        calculator = MetricsCalculator({
            'risk_free_rate': 0.02,
            'trading_days_per_year': 252
        })
        
        metric_list = [
            'total_return', 'cagr', 'sharpe_ratio', 'sortino_ratio',
            'max_drawdown', 'win_rate', 'profit_factor', 'num_trades'
        ]
        
        for model_name, result in self.results.items():
            metrics = result.get_metrics(metric_list)
            
            self.logger.info(f"\n  {model_name}:")
            self.logger.info(f"    Total Return: {metrics['total_return']*100:.2f}%")
            self.logger.info(f"    Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
            self.logger.info(f"    Max Drawdown: {metrics['max_drawdown']*100:.2f}%")
            self.logger.info(f"    Win Rate: {metrics['win_rate']*100:.1f}%")
        
        self.logger.info("\n  Metrics Calculation Test Complete")
    
    def test_model_comparison(self):
        """Test 8: Model Comparison"""
        self.logger.info("\n" + "=" * 80)
        self.logger.info("TEST 8: Model Comparison")
        self.logger.info("=" * 80)
        
        comparison_metrics = [
            'total_return', 'sharpe_ratio', 'max_drawdown',
            'win_rate', 'num_trades'
        ]
        
        comparison_data = []
        
        for model_name, result in self.results.items():
            metrics = result.get_metrics(comparison_metrics)
            metrics['model'] = model_name
            comparison_data.append(metrics)
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.set_index('model')
        
        self.logger.info("\n   Model Comparison:")
        self.logger.info("\n" + comparison_df.to_string())
        
        comparison_df.to_csv(self.test_dir / 'model_comparison.csv')
        self.logger.info(f"\n   Saved comparison to model_comparison.csv")
        
        self.logger.info("\n   Model Comparison Test Complete")
    
    def test_visualization(self):
        """Test 9: Visualization Generation"""
        self.logger.info("\n" + "=" * 80)
        self.logger.info("TEST 9: Visualization Generation")
        self.logger.info("=" * 80)
        
        viz_dir = self.test_dir / 'visualizations'
        viz_dir.mkdir(exist_ok=True)
        
        self.logger.info("\n   Generating dashboards...")
        
        priority_models = ['macd_standard', 'breakout_donchian', 'ma_fast']
        
        for model_name in priority_models:
            if model_name in self.results:
                result = self.results[model_name]
                
                dashboard_path = create_backtest_dashboard(
                    portfolio_values=result.get_equity_curve(),
                    returns=result.get_returns(),
                    trades=result.get_trades(),
                    metrics=result.get_metrics(),
                    positions=result.get_positions_history(),
                    output_path=str(viz_dir / f'{model_name}_dashboard.html')
                )
                
                self.logger.info(f"   {model_name} dashboard saved")
        
        self.logger.info("\n   Visualization Test Complete")
    
    def test_results_export(self):
        """Test 10: Results Export"""
        self.logger.info("\n" + "=" * 80)
        self.logger.info("TEST 10: Results Export")
        self.logger.info("=" * 80)
        
        export_dir = self.test_dir / 'exports'
        export_dir.mkdir(exist_ok=True)
        
        self.logger.info("\n   Exporting results...")
        
        for model_name, result in self.results.items():
            json_path = export_dir / f'{model_name}_results.json'
            result.to_json(str(json_path))
            self.logger.info(f"   {json_path.name}")
        
        self.logger.info("\n   Results Export Test Complete")
    
    def print_summary(self):
        """Print comprehensive test summary"""
        self.logger.info("\n" + "=" * 80)
        self.logger.info("TEST SUMMARY")
        self.logger.info("=" * 80)
        
        self.logger.info("\n   Overall Statistics:")
        self.logger.info(f"  Tickers tested: {len(self.tickers)}")
        self.logger.info(f"  Models tested: {len(self.models)}")
        self.logger.info(f"  Backtests run: {len(self.results)}")
        
        if self.data is not None:
            self.logger.info(f"  Data points: {len(self.data):,}")
            self.logger.info(f"  Features computed: {len(self.data.columns)}")
        
        best_sharpe = max(self.results.items(),
                         key=lambda x: x[1].get_metrics(['sharpe_ratio'])['sharpe_ratio'])
        
        self.logger.info(f"\n   Best Sharpe Ratio: {best_sharpe[0]}")
        sharpe_metrics = best_sharpe[1].get_metrics(['sharpe_ratio', 'total_return'])
        self.logger.info(f"    Sharpe: {sharpe_metrics['sharpe_ratio']:.2f}")
        self.logger.info(f"    Return: {sharpe_metrics['total_return']*100:.2f}%")
        
        self.logger.info(f"\n   All outputs saved to: {self.test_dir.absolute()}")


def main():
    """Run comprehensive integration test"""
    test = ComprehensiveFrameworkTest(test_dir="comprehensive_test_output")
    success = test.run_all_tests()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
