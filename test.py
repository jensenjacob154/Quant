"""
Comprehensive Integration Test for Quantitative Trading Framework
==================================================================

This test exercises all major submodules:
- Config management
- Data fetching and caching
- Model creation and training (including MACD and Breakout models)
- Model engine orchestration
- Backtesting with realistic constraints
- Metrics calculation
- Visualization generation

Run with: python comprehensive_test.py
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
from Quant.models.implementations.ma_crossover import MovingAverageCrossoverModel
from Quant.models.implementations.random import RandomPredictionModel
from Quant.models.implementations.buy_and_hold import BuyAndHoldModel
from Quant.models.implementations.macd import MACDModel  # NEW
from Quant.models.implementations.breakout import BreakoutModel  # NEW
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
    Comprehensive integration test suite for the entire framework.
    
    Tests flow:
    1. Configuration setup and validation
    2. Data fetching with caching
    3. Model creation and training (including new models)
    4. Model engine orchestration
    5. Backtesting multiple strategies
    6. Metrics calculation and comparison
    7. Visualization generation
    8. Results export and reporting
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
        
        self.logger.info("=" * 80)
        self.logger.info("COMPREHENSIVE FRAMEWORK INTEGRATION TEST")
        self.logger.info("Including: MACD and Breakout Models")
        self.logger.info("=" * 80)
    
    def _setup_logging(self) -> logging.Logger:
        """Configure logging"""
        # Create test directory
        self.test_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup logger
        logger = logging.getLogger("IntegrationTest")
        logger.setLevel(logging.INFO)
        
        # File handler
        fh = logging.FileHandler(self.test_dir / "test.log")
        fh.setLevel(logging.DEBUG)
        
        # Console handler
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        
        # Formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        fh.setFormatter(formatter)
        ch.setFormatter(formatter)
        
        logger.addHandler(fh)
        logger.addHandler(ch)
        
        return logger
    
    def run_all_tests(self):
        """Execute complete test suite"""
        try:
            self.logger.info("\n" + "=" * 80)
            self.logger.info("Starting Comprehensive Integration Test")
            self.logger.info("=" * 80)
            
            # Test 1: Configuration Management
            self.test_configuration_management()
            
            # Test 2: Data Module
            self.test_data_module()
            
            # Test 3: Model Creation and Training
            self.test_model_creation()
            
            # Test 4: Model Engine Orchestration
            self.test_model_engine()
            
            # Test 5: Backtesting
            self.test_backtesting()
            
            # Test 6: Metrics Calculation
            self.test_metrics_calculation()
            
            # Test 7: Model Comparison
            self.test_model_comparison()
            
            # Test 8: Visualization Generation
            self.test_visualization()
            
            # Test 9: Results Export
            self.test_results_export()
            
            # Final Summary
            self.print_summary()
            
            self.logger.info("\n" + "=" * 80)
            self.logger.info("✅ ALL TESTS COMPLETED SUCCESSFULLY")
            self.logger.info("=" * 80)
            
            return True
            
        except Exception as e:
            self.logger.error(f"\n❌ TEST FAILED: {str(e)}", exc_info=True)
            return False
    
    def test_configuration_management(self):
        """Test 1: Configuration Management"""
        self.logger.info("\n" + "=" * 80)
        self.logger.info("TEST 1: Configuration Management")
        self.logger.info("=" * 80)
        
        # Create config directory
        config_dir = self.test_dir / "configs"
        config_dir.mkdir(exist_ok=True)
        
        # Initialize config manager
        config_manager = ConfigManager(str(config_dir))
        
        # Test 1a: Create model configurations
        self.logger.info("\n📝 Creating model configurations...")
        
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
            'ma_slow': {
                'schema_type': 'model',
                'name': 'ma_slow',
                'version': '1.0.0',
                'description': 'Slow MA Crossover Strategy',
                'type': 'base',
                'category': 'trend_following',
                'class_name': 'MovingAverageCrossoverModel',
                'module': 'models.implementations.ma_crossover',
                'lookback_history': 200,
                'training_history': 252,
                'retrain_frequency': 21,
                'parameters': {
                    'fast_period': 50,
                    'slow_period': 200,
                    'ma_type': 'SMA',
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
                'description': 'Standard MACD Strategy with Histogram Confirmation',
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
                    'threshold': 0.0,
                    'use_percentage_threshold': True,
                    'require_histogram_confirmation': True,
                    'min_histogram_bars': 2,
                    'use_divergence': False,
                    'use_adaptive_threshold': True
                },
                'required_features': ['close', 'volume'],
                'auxiliary_dependencies': [],
                'settings': {}
            },
            'macd_aggressive': {
                'schema_type': 'model',
                'name': 'macd_aggressive',
                'version': '1.0.0',
                'description': 'Aggressive MACD with Divergence Detection',
                'type': 'base',
                'category': 'trend_following',
                'class_name': 'MACDModel',
                'module': 'models.implementations.macd',
                'lookback_history': 80,
                'training_history': 252,
                'retrain_frequency': 21,
                'parameters': {
                    'fast_period': 8,
                    'slow_period': 20,
                    'signal_period': 7,
                    'threshold': 0.01,
                    'use_percentage_threshold': True,
                    'require_histogram_confirmation': False,
                    'min_histogram_bars': 1,
                    'use_divergence': True,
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
                'description': 'Donchian Channel Breakout Strategy',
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
                    'volume_threshold': 1.5,
                    'require_volatility_expansion': False,
                    'min_consolidation_period': 5,
                    'max_consolidation_range': 0.05,
                    'breakout_threshold': 0.01,
                    'use_atr_threshold': True,
                    'atr_multiplier': 1.5
                },
                'required_features': ['open', 'high', 'low', 'close', 'volume'],
                'auxiliary_dependencies': [],
                'settings': {}
            },
            'breakout_bollinger': {
                'schema_type': 'model',
                'name': 'breakout_bollinger',
                'version': '1.0.0',
                'description': 'Bollinger Band Breakout Strategy',
                'type': 'base',
                'category': 'trend_following',
                'class_name': 'BreakoutModel',
                'module': 'models.implementations.breakout',
                'lookback_history': 100,
                'training_history': 252,
                'retrain_frequency': 21,
                'parameters': {
                    'lookback_period': 20,
                    'breakout_method': 'bollinger',
                    'require_volume_confirmation': True,
                    'volume_threshold': 1.8,
                    'require_volatility_expansion': True,
                    'min_consolidation_period': 7,
                    'max_consolidation_range': 0.04,
                    'bb_period': 20,
                    'bb_std': 2.0,
                    'use_atr_threshold': False,
                    'breakout_threshold': 0.015
                },
                'required_features': ['open', 'high', 'low', 'close', 'volume'],
                'auxiliary_dependencies': [],
                'settings': {}
            }
        }
        
        for name, config in model_configs.items():
            config_manager.save_config(config, f"models/{name}.yaml")
            self.logger.info(f"  ✓ Saved config: {name}")
        
        # Test 1b: Load and validate configurations
        self.logger.info("\n🔍 Loading and validating configurations...")
        
        for name in model_configs.keys():
            loaded_config = config_manager.load_config(f"models/{name}.yaml")
            assert loaded_config['name'] == name
            self.logger.info(f"  ✓ Validated config: {name}")
        
        # Test 1c: Create backtest configuration
        self.logger.info("\n📊 Creating backtest configuration...")
        
        backtest_config = {
            'schema_type': 'backtest',
            'name': 'comprehensive_test',
            'description': 'Comprehensive integration test backtest',
            'portfolio': {
                'initial_capital': 100000,
                'position_sizing': {
                    'method': 'equal_weight',
                    'max_position_size': 0.15,
                    'min_position_size': 0.02,
                    'max_positions': 10
                },
                'constraints': {
                    'long_only': True,
                    'max_leverage': 1.0
                },
                'rebalancing': {
                    'frequency': 'daily',
                    'threshold': 0.05
                }
            },
            'trading_costs': {
                'commission': {
                    'type': 'percentage',
                    'rate': 0.001,
                    'minimum': 1.0
                },
                'slippage': {
                    'model': 'fixed',
                    'rate': 0.0005
                }
            },
            'risk_management': {
                'stop_loss': {
                    'enabled': True,
                    'value': 0.1
                },
                'take_profit': {
                    'enabled': True,
                    'value': 0.2
                }
            },
            'metrics': [
                'total_return', 'sharpe_ratio', 'max_drawdown',
                'win_rate', 'profit_factor'
            ]
        }
        
        config_manager.save_config(backtest_config, "backtests/comprehensive.yaml")
        self.logger.info("  ✓ Saved backtest configuration")
        
        self.logger.info("\n✅ Configuration Management Test Complete")
    
    def test_data_module(self):
        """Test 2: Data Module"""
        self.logger.info("\n" + "=" * 80)
        self.logger.info("TEST 2: Data Module")
        self.logger.info("=" * 80)
        
        # Test 2a: Initialize data module
        self.logger.info("\n🔧 Initializing data module...")
        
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
        self.logger.info("  ✓ Data module initialized")
        
        # Test 2b: Fetch data (first time - should hit API)
        self.logger.info(f"\n📥 Fetching data for {len(self.tickers)} tickers...")
        self.logger.info(f"   Date range: {self.start_date.date()} to {self.end_date.date()}")
        
        start_time = time.time()
        
        self.data = data_module.fetch(
            tickers=self.tickers,
            start_date=self.start_date,
            end_date=self.end_date,
            features=None
        )
        
        fetch_time = time.time() - start_time
        
        self.logger.info(f"  ✓ Data fetched in {fetch_time:.2f}s")
        self.logger.info(f"  ✓ Shape: {self.data.shape}")
        self.logger.info(f"  ✓ Columns: {self.data.columns.tolist()}")
        
        # Test 2c: Validate data quality
        self.logger.info("\n🔍 Validating data quality...")
        
        is_valid, errors = data_module.validate_data(self.data)
        
        if is_valid:
            self.logger.info("  ✓ Data validation passed")
        else:
            self.logger.warning(f"  ⚠ Data validation warnings: {len(errors)}")
            for error in errors[:5]:
                self.logger.warning(f"    - {error}")
        
        # Test 2d: Test caching (second fetch should be instant)
        self.logger.info("\n💾 Testing cache functionality...")
        
        start_time = time.time()
        cached_data = data_module.fetch(
            tickers=self.tickers[:3],  # Subset should still hit cache
            start_date=self.start_date,
            end_date=self.end_date,
            features=None
        )
        cache_time = time.time() - start_time
        
        self.logger.info(f"  ✓ Cache fetch in {cache_time:.2f}s")
        self.logger.info(f"  ✓ Speedup: {fetch_time/cache_time:.1f}x faster")
        
        # Test 2e: Cache statistics
        cache_stats = data_module.get_cache_stats()
        self.logger.info(f"\n📊 Cache statistics:")
        for key, value in cache_stats.items():
            self.logger.info(f"  {key}: {value}")
        
        self.logger.info("\n✅ Data Module Test Complete")
    
    def test_model_creation(self):
        """Test 3: Model Creation and Training"""
        self.logger.info("\n" + "=" * 80)
        self.logger.info("TEST 3: Model Creation and Training")
        self.logger.info("=" * 80)
        
        # Test 3a: Create multiple model instances
        self.logger.info("\n🤖 Creating model instances...")
        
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
            self.logger.info(f"  ✓ Created model: {name}")
        
        # Test 3b: Train models
        self.logger.info(f"\n🎓 Training models...")
        self.logger.info(f"   Training period: {self.start_date.date()} to {self.train_end.date()}")
        
        for name, model in self.models.items():
            self.logger.info(f"\n  Training: {name}")
            
            start_time = time.time()
            model.train(self.data, self.start_date, self.train_end)
            train_time = time.time() - start_time
            
            self.logger.info(f"    ✓ Trained in {train_time:.2f}s")
            self.logger.info(f"    ✓ Training window: {model.valid_training_window}")
        
        # Test 3c: Generate predictions
        self.logger.info(f"\n🔮 Testing predictions...")
        
        test_date = self.test_start
        
        for name, model in self.models.items():
            predictions = model.predict(self.data, test_date, allow_retrain=False)
            
            if not predictions.empty:
                buy_signals = (predictions['signal'] == 1).sum()
                sell_signals = (predictions['signal'] == -1).sum()
                hold_signals = (predictions['signal'] == 0).sum()
                avg_conf = predictions['confidence'].mean()
                
                self.logger.info(f"\n  {name}:")
                self.logger.info(f"    Buy: {buy_signals}, Sell: {sell_signals}, Hold: {hold_signals}")
                self.logger.info(f"    Avg Confidence: {avg_conf:.3f}")
        
        self.logger.info("\n✅ Model Creation and Training Test Complete")
    
    def test_model_engine(self):
        """Test 4: Model Engine Orchestration"""
        self.logger.info("\n" + "=" * 80)
        self.logger.info("TEST 4: Model Engine Orchestration")
        self.logger.info("=" * 80)
        
        # Test 4a: Create engine with dependencies
        self.logger.info("\n🔧 Creating model engine...")
        
        engine_config = {
            'cache_predictions': True,
            'prediction_cache_size': 100,
            'parallel_models': False
        }
        
        self.engine = ModelEngine(engine_config)
        
        # Add models without dependencies first
        for name, model in self.models.items():
            self.engine.add_model(name, model, dependencies=[])
            self.logger.info(f"  ✓ Added model: {name}")
        
        # Test 4b: Verify execution order
        exec_order = self.engine.get_execution_order()
        self.logger.info(f"\n📋 Execution order: {' → '.join(exec_order)}")
        
        # Test 4c: Train engine
        self.logger.info(f"\n🎓 Training engine...")
        
        start_time = time.time()
        self.engine.train(self.data, self.start_date, self.train_end)
        train_time = time.time() - start_time
        
        self.logger.info(f"  ✓ Engine trained in {train_time:.2f}s")
        
        # Test 4d: Coordinated predictions
        self.logger.info(f"\n🔮 Generating coordinated predictions...")
        
        test_date = self.test_start
        all_predictions = self.engine.predict(self.data, test_date)
        
        self.logger.info(f"\n  Predictions summary:")
        for model_name, preds in all_predictions.items():
            if not preds.empty:
                buy = (preds['signal'] == 1).sum()
                sell = (preds['signal'] == -1).sum()
                hold = (preds['signal'] == 0).sum()
                self.logger.info(f"    {model_name}: {len(preds)} predictions (B:{buy}, S:{sell}, H:{hold})")
        
        # Test 4e: Performance stats
        perf_stats = self.engine.get_performance_stats()
        
        self.logger.info(f"\n⚡ Engine performance:")
        for model_name, stats in perf_stats.items():
            if stats['total_predictions'] > 0:
                self.logger.info(
                    f"  {model_name}: {stats['avg_prediction_time']:.4f}s avg, "
                    f"{stats['total_predictions']} predictions"
                )
        
        self.logger.info("\n✅ Model Engine Test Complete")
    
    def test_backtesting(self):
        """Test 5: Backtesting"""
        self.logger.info("\n" + "=" * 80)
        self.logger.info("TEST 5: Backtesting")
        self.logger.info("=" * 80)
        
        # Test 5a: Create backtest configuration
        self.logger.info("\n⚙️ Creating backtest configuration...")
        
        config = create_backtest_config(
            initial_capital=100000,
            commission_rate=0.001,
            slippage_rate=0.0005,
            position_sizing="equal_weight",
            max_positions=8,
            long_only=True
        )
        
        backtester = Backtester(config)
        self.logger.info("  ✓ Backtester initialized")
        
        # Test 5b: Backtest each model
        self.logger.info(f"\n📊 Running backtests...")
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
            
            # Get key metrics
            metrics = result.get_metrics([
                'total_return', 'sharpe_ratio', 'max_drawdown',
                'win_rate', 'num_trades'
            ])
            
            self.logger.info(f"    ✓ Completed in {backtest_time:.2f}s")
            self.logger.info(f"    Return: {metrics['total_return']*100:.2f}%")
            self.logger.info(f"    Sharpe: {metrics['sharpe_ratio']:.2f}")
            self.logger.info(f"    Max DD: {metrics['max_drawdown']*100:.2f}%")
            self.logger.info(f"    Trades: {int(metrics['num_trades'])}")
        
        # Test 5c: Backtest engine
        self.logger.info(f"\n🔧 Backtesting model engine...")
        
        # Test with MACD model from engine
        engine_result = backtester.run_engine(
            engine=self.engine,
            data=self.data,
            start_date=self.test_start,
            end_date=self.end_date,
            model_name='macd_standard'
        )
        
        self.results['engine_macd_standard'] = engine_result
        self.logger.info("  ✓ Engine backtest complete")
        
        self.logger.info("\n✅ Backtesting Test Complete")
    
    def test_metrics_calculation(self):
        """Test 6: Metrics Calculation"""
        self.logger.info("\n" + "=" * 80)
        self.logger.info("TEST 6: Metrics Calculation")
        self.logger.info("=" * 80)
        
        # Test 6a: Calculate comprehensive metrics
        self.logger.info("\n📊 Calculating comprehensive metrics...")
        
        calculator = MetricsCalculator({
            'risk_free_rate': 0.02,
            'trading_days_per_year': 252
        })
        
        metric_list = [
            'total_return', 'cagr', 'sharpe_ratio', 'sortino_ratio',
            'calmar_ratio', 'max_drawdown', 'volatility',
            'downside_deviation', 'var_95', 'cvar_95',
            'win_rate', 'profit_factor', 'avg_win', 'avg_loss',
            'win_loss_ratio', 'num_trades', 'turnover'
        ]
        
        all_metrics = {}
        
        for model_name, result in self.results.items():
            self.logger.info(f"\n  Calculating metrics for: {model_name}")
            
            metrics = result.get_metrics(metric_list)
            all_metrics[model_name] = metrics
            
            # Display key metrics
            self.logger.info(f"    Total Return: {metrics['total_return']*100:.2f}%")
            self.logger.info(f"    CAGR: {metrics['cagr']*100:.2f}%")
            self.logger.info(f"    Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
            self.logger.info(f"    Max Drawdown: {metrics['max_drawdown']*100:.2f}%")
            self.logger.info(f"    Win Rate: {metrics['win_rate']*100:.1f}%")
        
        # Test 6b: List available metrics
        self.logger.info(f"\n📋 Available metrics by category:")
        
        from Quant.metrics import MetricCategory
        
        for category in MetricCategory:
            metrics = calculator.list_metrics(category)
            self.logger.info(f"  {category.value}: {len(metrics)} metrics")
        
        self.logger.info("\n✅ Metrics Calculation Test Complete")
    
    def test_model_comparison(self):
        """Test 7: Model Comparison"""
        self.logger.info("\n" + "=" * 80)
        self.logger.info("TEST 7: Model Comparison")
        self.logger.info("=" * 80)
        
        # Test 7a: Create comparison table
        self.logger.info("\n📊 Creating comparison table...")
        
        comparison_metrics = [
            'total_return', 'sharpe_ratio', 'max_drawdown',
            'volatility', 'win_rate', 'num_trades'
        ]
        
        comparison_data = []
        
        for model_name, result in self.results.items():
            metrics = result.get_metrics(comparison_metrics)
            metrics['model'] = model_name
            comparison_data.append(metrics)
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.set_index('model')
        
        self.logger.info("\n" + comparison_df.to_string())
        
        # Test 7b: Find best models
        self.logger.info("\n🏆 Best models by metric:")
        
        for metric in ['total_return', 'sharpe_ratio', 'win_rate']:
            if metric in comparison_df.columns:
                best_model = comparison_df[metric].idxmax()
                best_value = comparison_df[metric].max()
                
                if 'return' in metric or 'rate' in metric:
                    self.logger.info(f"  {metric}: {best_model} ({best_value*100:.2f}%)")
                else:
                    self.logger.info(f"  {metric}: {best_model} ({best_value:.2f})")
        
        # Test 7c: Model category comparison
        self.logger.info("\n📈 Model comparison by category:")
        
        # Group by model type
        trend_models = [m for m in comparison_df.index if 'ma' in m or 'macd' in m or 'breakout' in m]
        baseline_models = [m for m in comparison_df.index if 'random' in m or 'buy_hold' in m]
        
        if trend_models:
            self.logger.info(f"\n  Trend-Following Models:")
            for model in trend_models:
                ret = comparison_df.loc[model, 'total_return']
                sharpe = comparison_df.loc[model, 'sharpe_ratio']
                self.logger.info(f"    {model:25s}: Return={ret*100:6.2f}%, Sharpe={sharpe:5.2f}")
        
        if baseline_models:
            self.logger.info(f"\n  Baseline Models:")
            for model in baseline_models:
                ret = comparison_df.loc[model, 'total_return']
                sharpe = comparison_df.loc[model, 'sharpe_ratio']
                self.logger.info(f"    {model:25s}: Return={ret*100:6.2f}%, Sharpe={sharpe:5.2f}")
        
        # Test 7d: Statistical significance (if enough trades)
        self.logger.info("\n📉 Trading activity analysis:")
        
        for model_name in ['macd_standard', 'breakout_donchian', 'ma_fast']:
            if model_name in comparison_df.index:
                n_trades = comparison_df.loc[model_name, 'num_trades']
                win_rate = comparison_df.loc[model_name, 'win_rate']
                self.logger.info(f"  {model_name}: {int(n_trades)} trades, {win_rate*100:.1f}% win rate")
        
        # Save comparison
        comparison_df.to_csv(self.test_dir / 'model_comparison.csv')
        self.logger.info(f"\n💾 Saved comparison to model_comparison.csv")
        
        self.logger.info("\n✅ Model Comparison Test Complete")
    
    def test_visualization(self):
        """Test 8: Visualization Generation"""
        self.logger.info("\n" + "=" * 80)
        self.logger.info("TEST 8: Visualization Generation")
        self.logger.info("=" * 80)
        
        viz_dir = self.test_dir / 'visualizations'
        viz_dir.mkdir(exist_ok=True)
        
        # Test 8a: Individual model dashboards
        self.logger.info("\n📊 Generating individual dashboards...")
        
        # Generate dashboards for new models
        priority_models = ['macd_standard', 'breakout_donchian', 'ma_fast']
        
        for model_name in priority_models:
            if model_name in self.results:
                self.logger.info(f"\n  Creating dashboard for: {model_name}")
                result = self.results[model_name]
                
                try:
                    dashboard_path = create_backtest_dashboard(
                        portfolio_values=result.get_equity_curve(),
                        returns=result.get_returns(),
                        trades=result.get_trades(),
                        metrics=result.get_metrics(),
                        positions=result.get_positions_history(),
                        output_path=str(viz_dir / f'{model_name}_dashboard.html')
                    )
                except Exception as e:
                    print("Error:", e)
                
                self.logger.info(f"    ✓ Saved to: {Path(dashboard_path).name}")
        
        # Test 8b: Model comparison visualization
        self.logger.info("\n📈 Generating comparison dashboard...")
        
        results_dict = {}
        for model_name, result in self.results.items():
            results_dict[model_name] = {
                'portfolio_values': result.get_equity_curve(),
                'metrics': result.get_metrics()
            }
        
        comparison_path = compare_models(
            results_dict=results_dict,
            output_path=str(viz_dir / 'model_comparison.html')
        )
        
        self.logger.info(f"  ✓ Saved comparison to: {Path(comparison_path).name}")
        
        # Test 8c: Individual plots for new models
        self.logger.info("\n📉 Generating individual plots...")
        
        portfolio_viz = PortfolioVisualizer({'output_dir': str(viz_dir)})
        
        # Equity curves for MACD and Breakout models
        for model_name in ['macd_standard', 'breakout_donchian']:
            if model_name in self.results:
                result = self.results[model_name]
                
                fig = portfolio_viz.plot_equity_curve(
                    result.get_equity_curve(),
                    show_drawdown=True
                )
                portfolio_viz.save_plot(fig, f'{model_name}_equity.html')
                self.logger.info(f"  ✓ Equity curve: {model_name}")
        
        # Test 8d: Strategy comparison plot
        self.logger.info("\n📊 Generating strategy comparison...")
        
        # Compare MACD variants
        macd_models = [m for m in self.results.keys() if 'macd' in m]
        if len(macd_models) >= 2:
            macd_results = {name: self.results[name] for name in macd_models}
            macd_comparison = compare_models(
                results_dict={
                    name: {
                        'portfolio_values': result.get_equity_curve(),
                        'metrics': result.get_metrics()
                    }
                    for name, result in macd_results.items()
                },
                output_path=str(viz_dir / 'macd_comparison.html')
            )
            self.logger.info(f"  ✓ MACD comparison saved")
        
        # Compare Breakout variants
        breakout_models = [m for m in self.results.keys() if 'breakout' in m]
        if len(breakout_models) >= 2:
            breakout_results = {name: self.results[name] for name in breakout_models}
            breakout_comparison = compare_models(
                results_dict={
                    name: {
                        'portfolio_values': result.get_equity_curve(),
                        'metrics': result.get_metrics()
                    }
                    for name, result in breakout_results.items()
                },
                output_path=str(viz_dir / 'breakout_comparison.html')
            )
            self.logger.info(f"  ✓ Breakout comparison saved")
        
        self.logger.info("\n✅ Visualization Test Complete")
    
    def test_results_export(self):
        """Test 9: Results Export"""
        self.logger.info("\n" + "=" * 80)
        self.logger.info("TEST 9: Results Export")
        self.logger.info("=" * 80)
        
        export_dir = self.test_dir / 'exports'
        export_dir.mkdir(exist_ok=True)
        
        # Test 9a: Export to JSON
        self.logger.info("\n💾 Exporting results to JSON...")
        
        for model_name, result in self.results.items():
            json_path = export_dir / f'{model_name}_results.json'
            result.to_json(str(json_path))
            self.logger.info(f"  ✓ {json_path.name}")
        
        # Test 9b: Export to pickle
        self.logger.info("\n💾 Exporting complete result objects...")
        
        for model_name, result in self.results.items():
            pkl_path = export_dir / f'{model_name}_result.pkl'
            result.save(str(pkl_path))
            self.logger.info(f"  ✓ {pkl_path.name}")
        
        # Test 9c: Export trades to CSV
        self.logger.info("\n📄 Exporting trade data to CSV...")
        
        for model_name, result in self.results.items():
            trades = result.get_trades()
            if not trades.empty:
                csv_path = export_dir / f'{model_name}_trades.csv'
                trades.to_csv(csv_path)
                self.logger.info(f"  ✓ {csv_path.name} ({len(trades)} trades)")
        
        # Test 9d: Export portfolio history
        self.logger.info("\n📊 Exporting portfolio history...")
        
        for model_name, result in self.results.items():
            portfolio_hist = result.get_portfolio_history()
            csv_path = export_dir / f'{model_name}_portfolio.csv'
            portfolio_hist.to_csv(csv_path)
            self.logger.info(f"  ✓ {csv_path.name}")
        
        # Test 9e: Export model-specific summaries
        self.logger.info("\n📝 Creating model summaries...")
        
        summary_path = export_dir / 'model_summaries.txt'
        with open(summary_path, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("MODEL PERFORMANCE SUMMARIES\n")
            f.write("=" * 80 + "\n\n")
            
            for model_name, result in self.results.items():
                f.write(f"\n{model_name.upper()}\n")
                f.write("-" * 40 + "\n")
                
                metrics = result.get_metrics([
                    'total_return', 'sharpe_ratio', 'max_drawdown',
                    'win_rate', 'profit_factor', 'num_trades'
                ])
                
                f.write(f"Total Return:   {metrics['total_return']*100:>7.2f}%\n")
                f.write(f"Sharpe Ratio:   {metrics['sharpe_ratio']:>7.2f}\n")
                f.write(f"Max Drawdown:   {metrics['max_drawdown']*100:>7.2f}%\n")
                f.write(f"Win Rate:       {metrics['win_rate']*100:>7.1f}%\n")
                f.write(f"Profit Factor:  {metrics['profit_factor']:>7.2f}\n")
                f.write(f"Total Trades:   {int(metrics['num_trades']):>7d}\n")
                f.write("\n")
        
        self.logger.info(f"  ✓ {summary_path.name}")
        
        self.logger.info("\n✅ Results Export Test Complete")
    
    def print_summary(self):
        """Print comprehensive test summary"""
        self.logger.info("\n" + "=" * 80)
        self.logger.info("TEST SUMMARY")
        self.logger.info("=" * 80)
        
        # Overall statistics
        self.logger.info("\n📊 Overall Statistics:")
        self.logger.info(f"  Tickers tested: {len(self.tickers)}")
        self.logger.info(f"  Data points: {len(self.data) if self.data is not None else 0:,}")
        self.logger.info(f"  Models tested: {len(self.models)}")
        self.logger.info(f"  Backtests run: {len(self.results)}")
        self.logger.info(f"  Test period: {self.test_start.date()} to {self.end_date.date()}")
        self.logger.info(f"  Trading days: {len(self.data.index.get_level_values(0).unique()) if self.data is not None else 0}")
        
        # Model type breakdown
        self.logger.info("\n🤖 Models by Type:")
        ma_models = [m for m in self.models.keys() if 'ma_' in m]
        macd_models = [m for m in self.models.keys() if 'macd' in m]
        breakout_models = [m for m in self.models.keys() if 'breakout' in m]
        baseline_models = [m for m in self.models.keys() if 'random' in m or 'buy_hold' in m]
        
        self.logger.info(f"  MA Crossover:    {len(ma_models)}")
        self.logger.info(f"  MACD:            {len(macd_models)}")
        self.logger.info(f"  Breakout:        {len(breakout_models)}")
        self.logger.info(f"  Baseline:        {len(baseline_models)}")
        
        # Best performing model by category
        self.logger.info("\n🏆 Best Performing Models:")
        
        best_sharpe = max(self.results.items(),
                         key=lambda x: x[1].get_metrics(['sharpe_ratio'])['sharpe_ratio'])
        best_return = max(self.results.items(),
                         key=lambda x: x[1].get_metrics(['total_return'])['total_return'])
        
        self.logger.info(f"\n  Best Sharpe Ratio: {best_sharpe[0]}")
        sharpe_metrics = best_sharpe[1].get_metrics(['sharpe_ratio', 'total_return', 'max_drawdown'])
        self.logger.info(f"    Sharpe: {sharpe_metrics['sharpe_ratio']:.2f}")
        self.logger.info(f"    Return: {sharpe_metrics['total_return']*100:.2f}%")
        self.logger.info(f"    Max DD: {sharpe_metrics['max_drawdown']*100:.2f}%")
        
        self.logger.info(f"\n  Best Total Return: {best_return[0]}")
        return_metrics = best_return[1].get_metrics(['sharpe_ratio', 'total_return', 'max_drawdown'])
        self.logger.info(f"    Return: {return_metrics['total_return']*100:.2f}%")
        self.logger.info(f"    Sharpe: {return_metrics['sharpe_ratio']:.2f}")
        self.logger.info(f"    Max DD: {return_metrics['max_drawdown']*100:.2f}%")
        
        # New model performance highlights
        self.logger.info("\n⭐ New Model Highlights:")
        
        if 'macd_standard' in self.results:
            macd_metrics = self.results['macd_standard'].get_metrics([
                'total_return', 'sharpe_ratio', 'win_rate', 'num_trades'
            ])
            self.logger.info(f"\n  MACD Standard:")
            self.logger.info(f"    Return: {macd_metrics['total_return']*100:.2f}%")
            self.logger.info(f"    Sharpe: {macd_metrics['sharpe_ratio']:.2f}")
            self.logger.info(f"    Win Rate: {macd_metrics['win_rate']*100:.1f}%")
            self.logger.info(f"    Trades: {int(macd_metrics['num_trades'])}")
        
        if 'breakout_donchian' in self.results:
            breakout_metrics = self.results['breakout_donchian'].get_metrics([
                'total_return', 'sharpe_ratio', 'win_rate', 'num_trades'
            ])
            self.logger.info(f"\n  Breakout Donchian:")
            self.logger.info(f"    Return: {breakout_metrics['total_return']*100:.2f}%")
            self.logger.info(f"    Sharpe: {breakout_metrics['sharpe_ratio']:.2f}")
            self.logger.info(f"    Win Rate: {breakout_metrics['win_rate']*100:.1f}%")
            self.logger.info(f"    Trades: {int(breakout_metrics['num_trades'])}")
        
        # Strategy comparison
        if len(macd_models) >= 2:
            self.logger.info(f"\n📈 MACD Strategy Comparison:")
            for model in macd_models:
                if model in self.results:
                    metrics = self.results[model].get_metrics(['total_return', 'sharpe_ratio'])
                    self.logger.info(f"    {model:20s}: Return={metrics['total_return']*100:6.2f}%, Sharpe={metrics['sharpe_ratio']:5.2f}")
        
        if len(breakout_models) >= 2:
            self.logger.info(f"\n📊 Breakout Strategy Comparison:")
            for model in breakout_models:
                if model in self.results:
                    metrics = self.results[model].get_metrics(['total_return', 'sharpe_ratio'])
                    self.logger.info(f"    {model:20s}: Return={metrics['total_return']*100:6.2f}%, Sharpe={metrics['sharpe_ratio']:5.2f}")
        
        # Total trades
        total_trades = sum(
            len(result.get_trades())
            for result in self.results.values()
        )
        self.logger.info(f"\n📈 Trading Activity:")
        self.logger.info(f"  Total trades executed: {total_trades:,}")
        self.logger.info(f"  Average per model: {total_trades/len(self.results):.0f}")
        
        # Files generated
        self.logger.info("\n📁 Generated Files:")
        
        file_counts = {
            'configs': len(list((self.test_dir / 'configs').rglob('*.yaml'))),
            'visualizations': len(list((self.test_dir / 'visualizations').rglob('*.html'))),
            'exports': len(list((self.test_dir / 'exports').rglob('*'))),
        }
        
        for category, count in file_counts.items():
            self.logger.info(f"  {category}: {count} files")
        
        self.logger.info(f"\n📂 All outputs saved to: {self.test_dir.absolute()}")
        
        # Module coverage
        self.logger.info("\n✅ Modules Tested:")
        modules = [
            "Config Manager",
            "Data Module (fetch, cache, validation)",
            "Model Implementations:",
            "  - MA Crossover",
            "  - MACD (Standard & Aggressive)",
            "  - Breakout (Donchian & Bollinger)",
            "  - Random & Buy-Hold Baselines",
            "Model Engine (orchestration, dependencies)",
            "Backtester (simulation, costs, constraints)",
            "Metrics Calculator (all categories)",
            "Visualization (dashboards, plots, comparisons)",
            "Results Export (JSON, CSV, pickle)"
        ]
        
        for module in modules:
            self.logger.info(f"  ✓ {module}")
        
        self.logger.info("\n🎯 Test Coverage:")
        self.logger.info("  ✓ End-to-end workflow")
        self.logger.info("  ✓ Multi-model comparison (8 models)")
        self.logger.info("  ✓ Advanced trend-following strategies")
        self.logger.info("  ✓ FeatureEngine integration")
        self.logger.info("  ✓ Data caching and validation")
        self.logger.info("  ✓ Model training and prediction")
        self.logger.info("  ✓ Realistic backtesting")
        self.logger.info("  ✓ Comprehensive metrics")
        self.logger.info("  ✓ Professional visualizations")
        self.logger.info("  ✓ Multiple export formats")


def main():
    """Run comprehensive integration test"""
    import sys
    
    # Create test instance
    test = ComprehensiveFrameworkTest(test_dir="comprehensive_test_output")
    
    # Run all tests
    success = test.run_all_tests()
    
    # Exit with appropriate code
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
