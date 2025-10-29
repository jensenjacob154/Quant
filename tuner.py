"""
Hyperparameter Tuning - Test Examples
======================================

Comprehensive examples demonstrating:
1. Single model tuning
2. Model engine sequential tuning
3. Model engine joint tuning
4. Multi-objective optimization
"""

import numpy as np
import pandas as pd
import logging
from datetime import datetime
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

# ============================================================================
# EXAMPLE 1: Single Model Tuning
# ============================================================================

def example_1_single_model_tuning():
    """
    Example 1: Tune hyperparameters for a single model (MACD).
    """
    print("\n" + "="*80)
    print("EXAMPLE 1: Single Model Hyperparameter Tuning")
    print("="*80)
    
    from Quant.hyperparameter import HyperparameterTuner, TuningConfig, create_tuning_config
    from Quant.models.implementations.macd import MACDModel
    from Quant.data.module import DataModule
    from Quant.backtest import create_backtest_config
    
    # Step 1: Create sample data
    print("\n📊 Step 1: Creating sample data...")
    
    dates = pd.date_range('2020-01-01', '2023-12-31', freq='D')
    tickers = ['AAPL', 'GOOGL', 'MSFT', 'AMZN', 'TSLA']
    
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
    
    print(f"✅ Created data: {data.shape[0]} rows, {len(tickers)} tickers")
    
    # Step 2: Generate data chunks for cross-validation
    print("\n🔄 Step 2: Generating data chunks...")
    
    from Quant.data.chunks import ChunkGenerator
    
    chunk_gen = ChunkGenerator(seed=42)
    train_tickers, test_tickers = chunk_gen.generate_chunks(tickers, 3, 0.8)
    
    # Create data chunks
    train_chunks = []
    for chunk_tickers in train_tickers:
        valid_tickers = [t for t in chunk_tickers if t is not None]
        chunk_data = data.loc[data.index.get_level_values('ticker').isin(valid_tickers)]
        train_chunks.append(chunk_data)
    
    test_chunks = []
    for chunk_tickers in test_tickers:
        valid_tickers = [t for t in chunk_tickers if t is not None]
        chunk_data = data.loc[data.index.get_level_values('ticker').isin(valid_tickers)]
        test_chunks.append(chunk_data)
    
    print(f"✅ Created {len(train_chunks)} training chunks, {len(test_chunks)} test chunks")
    
    # Step 3: Define hyperparameter space
    print("\n🎯 Step 3: Defining hyperparameter space...")
    
    hyperparameter_space = {
        'short_period': {
            'type': 'categorical',
            'values': [8, 10, 12, 15],
            'default': 12,
            'description': 'Fast EMA period'
        },
        'long_period': {
            'type': 'int',
            'range': [20, 40],
            'step': 2,
            'default': 26,
            'description': 'Slow EMA period'
        },
        'signal_period': {
            'type': 'int',
            'range': [7, 12],
            'default': 9,
            'description': 'Signal line period'
        },
        'threshold': {
            'type': 'float',
            'range': [0.001, 0.05],
            'step': 0.005,
            'default': 0.02,
            'description': 'Signal threshold'
        }
    }
    
    print(f"✅ Defined {len(hyperparameter_space)} hyperparameters")
    
    # Step 4: Create tuning configuration
    print("\n⚙️ Step 4: Creating tuning configuration...")
    
    tuning_config = create_tuning_config(
        n_trials=20,  # Use more trials in production
        metric='sharpe_ratio',
        direction='maximize',
        sampler='TPESampler',
        enable_pruning=True,
        enable_early_stopping=True,
        n_jobs=1
    )
    
    print(f"✅ Configuration created: {tuning_config.n_trials} trials")
    
    # Step 5: Create backtest configuration
    print("\n💼 Step 5: Creating backtest configuration...")
    
    backtest_config = create_backtest_config(
        initial_capital=100000,
        commission_rate=0.001,
        slippage_rate=0.0005,
        position_sizing='equal_weight',
        max_positions=3,
        long_only=True
    )
    
    print("✅ Backtest configuration created")
    
    # Step 6: Create base model configuration
    print("\n🤖 Step 6: Creating base model configuration...")
    
    base_config = {
        'name': 'macd_tuning',
        'type': 'base',
        'lookback_history': 50,
        'training_history': 252,
        'retrain_frequency': 21,
        'parameters': {
            'short_period': 12,
            'long_period': 26,
            'signal_period': 9,
            'threshold': 0.02
        }
    }
    
    print("✅ Base configuration created")
    
    # Step 7: Run tuning
    print("\n🚀 Step 7: Running hyperparameter tuning...")
    print("This may take a few minutes...")
    
    tuner = HyperparameterTuner(tuning_config)
    
    result = tuner.tune(
        model_class=MACDModel,
        data_chunks=(train_chunks, test_chunks),
        base_config=base_config,
        hyperparameter_space=hyperparameter_space,
        backtest_config=backtest_config
    )
    
    print("\n✅ Tuning complete!")
    
    # Step 8: Analyze results
    print("\n📊 Step 8: Analyzing results...")
    
    best_config = result.get_best_config()
    
    print("\n🏆 Best Configuration:")
    print("-" * 60)
    for param, value in best_config['parameters'].items():
        print(f"  {param:20s}: {value}")
    
    print(f"\n📈 Performance:")
    print(f"  Training Score: {best_config['training_score']:.4f}")
    print(f"  Test Score Mean: {best_config['test_score_mean']:.4f}")
    print(f"  Test Score Std: {best_config['test_score_std']:.4f}")
    
    # Step 9: Save results
    print("\n💾 Step 9: Saving results...")
    
    output_dir = Path("results/tuning/example1")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    result.save(str(output_dir / "tuning_result.json"))
    print(f"✅ Saved results to {output_dir / 'tuning_result.json'}")
    
    # Generate report
    result.to_html_report(str(output_dir / "tuning_report.html"))
    print(f"✅ Generated HTML report at {output_dir / 'tuning_report.html'}")
    
    print("\n" + "="*80)
    print("✅ EXAMPLE 1 COMPLETE")
    print("="*80)
    
    return result


# ============================================================================
# EXAMPLE 2: Model Engine Sequential Tuning
# ============================================================================

def example_2_engine_sequential_tuning():
    """
    Example 2: Tune each model in an engine sequentially.
    """
    print("\n" + "="*80)
    print("EXAMPLE 2: Model Engine Sequential Tuning")
    print("="*80)
    
    from Quant.hyperparameter import HyperparameterTuner, create_tuning_config
    from Quant.models.implementations.ma_crossover import MovingAverageCrossoverModel
    from Quant.models.implementations.macd import MACDModel
    from Quant.models.implementations.breakout import BreakoutModel
    from Quant.backtest import create_backtest_config
    
    # Step 1: Create sample data (reuse from example 1)
    print("\n📊 Step 1: Creating sample data...")
    
    dates = pd.date_range('2020-01-01', '2023-12-31', freq='D')
    tickers = ['AAPL', 'GOOGL', 'MSFT', 'AMZN', 'TSLA', 'NVDA', 'META', 'JPM']
    
    data_list = []
    for ticker in tickers:
        np.random.seed(hash(ticker) % 2**32)
        n_days = len(dates)
        returns = np.random.normal(0.0005, 0.02, n_days)
        prices = 100 * np.exp(np.cumsum(returns))
        
        df = pd.DataFrame({
            'date': dates,
            'ticker': ticker,
            'close': prices,
            'volume': np.random.randint(1000000, 10000000, n_days),
            'open': prices * (1 + np.random.uniform(-0.01, 0.01, n_days)),
            'high': prices * (1 + np.random.uniform(0, 0.02, n_days)),
            'low': prices * (1 + np.random.uniform(-0.02, 0, n_days)),
        })
        data_list.append(df)
    
    data = pd.concat(data_list, ignore_index=True)
    data = data.set_index(['date', 'ticker'])
    
    print(f"✅ Created data: {data.shape[0]} rows, {len(tickers)} tickers")
    
    # Step 2: Generate data chunks
    print("\n🔄 Step 2: Generating data chunks...")
    
    from Quant.data.chunks import ChunkGenerator
    
    chunk_gen = ChunkGenerator(seed=42)
    train_tickers, test_tickers = chunk_gen.generate_chunks(tickers, 4, 0.75)
    
    train_chunks = []
    for chunk_tickers in train_tickers:
        valid_tickers = [t for t in chunk_tickers if t is not None]
        chunk_data = data.loc[data.index.get_level_values('ticker').isin(valid_tickers)]
        train_chunks.append(chunk_data)
    
    test_chunks = []
    for chunk_tickers in test_tickers:
        valid_tickers = [t for t in chunk_tickers if t is not None]
        chunk_data = data.loc[data.index.get_level_values('ticker').isin(valid_tickers)]
        test_chunks.append(chunk_data)
    
    print(f"✅ Created {len(train_chunks)} training chunks, {len(test_chunks)} test chunks")
    
    # Step 3: Define engine configuration
    print("\n🏗️ Step 3: Defining engine configuration...")
    
    engine_config = {
        'execution': {
            'cache_predictions': True,
            'parallel_models': False
        },
        'models': [
            {
                'name': 'ma_fast',
                'type': 'base',
                'class_name': 'MovingAverageCrossover',
                'module': 'models.implementations.ma_crossover',
                'lookback_history': 100,
                'training_history': 252,
                'retrain_frequency': 21,
                'dependencies': [],
                'parameters': {
                    'fast_period': 10,
                    'slow_period': 30,
                    'ma_type': 'SMA'
                }
            },
            {
                'name': 'macd',
                'type': 'base',
                'class_name': 'MACDModel',
                'module': 'models.implementations.macd',
                'lookback_history': 50,
                'training_history': 252,
                'retrain_frequency': 21,
                'dependencies': [],
                'parameters': {
                    'short_period': 12,
                    'long_period': 26,
                    'signal_period': 9
                }
            },
            {
                'name': 'breakout',
                'type': 'base',
                'class_name': 'BreakoutModel',
                'module': 'models.implementations.breakout',
                'lookback_history': 50,
                'training_history': 252,
                'retrain_frequency': 21,
                'dependencies': [],
                'parameters': {
                    'lookback_period': 20,
                    'breakout_method': 'donchian'
                }
            }
        ]
    }
    
    print(f"✅ Engine configured with {len(engine_config['models'])} models")
    
    # Step 4: Define hyperparameter spaces for each model
    print("\n🎯 Step 4: Defining hyperparameter spaces...")
    
    hyperparameter_spaces = {
        'ma_fast': {
            'fast_period': {
                'type': 'categorical',
                'values': [5, 10, 15, 20],
                'default': 10
            },
            'slow_period': {
                'type': 'categorical',
                'values': [20, 30, 40, 50],
                'default': 30
            }
        },
        'macd': {
            'short_period': {
                'type': 'categorical',
                'values': [8, 10, 12, 15],
                'default': 12
            },
            'long_period': {
                'type': 'categorical',
                'values': [20, 26, 30, 35],
                'default': 26
            },
            'signal_period': {
                'type': 'int',
                'range': [7, 12],
                'default': 9
            }
        },
        'breakout': {
            'lookback_period': {
                'type': 'categorical',
                'values': [10, 15, 20, 30],
                'default': 20
            },
            'breakout_method': {
                'type': 'categorical',
                'values': ['donchian', 'bollinger', 'range'],
                'default': 'donchian'
            }
        }
    }
    
    print(f"✅ Defined hyperparameter spaces for {len(hyperparameter_spaces)} models")
    
    # Step 5: Create tuning configuration
    print("\n⚙️ Step 5: Creating tuning configuration...")
    
    tuning_config = create_tuning_config(
        n_trials=15,  # Fewer trials per model since we tune 3 models
        metric='sharpe_ratio',
        direction='maximize',
        sampler='TPESampler',
        enable_pruning=True,
        enable_early_stopping=True,
        n_jobs=1
    )
    
    print(f"✅ Configuration: {tuning_config.n_trials} trials per model")
    
    # Step 6: Create backtest configuration
    print("\n💼 Step 6: Creating backtest configuration...")
    
    backtest_config = create_backtest_config(
        initial_capital=100000,
        commission_rate=0.001,
        slippage_rate=0.0005,
        position_sizing='equal_weight',
        max_positions=4,
        long_only=True
    )
    
    print("✅ Backtest configuration created")
    
    # Step 7: Run sequential tuning
    print("\n🚀 Step 7: Running sequential engine tuning...")
    print("This will tune each model independently...")
    
    tuner = HyperparameterTuner(tuning_config)
    
    result = tuner.tune_engine(
        engine_config=engine_config,
        data_chunks=(train_chunks, test_chunks),
        hyperparameter_spaces=hyperparameter_spaces,
        backtest_config=backtest_config,
        tune_all_models=False  # Sequential tuning
    )
    
    print("\n✅ Sequential tuning complete!")
    
    # Step 8: Analyze results
    print("\n📊 Step 8: Analyzing results...")
    
    summary = result.get_summary()
    
    print("\n🏆 Best Configuration Per Model:")
    print("-" * 80)
    
    for model_name, model_summary in summary['models'].items():
        print(f"\n{model_name}:")
        print(f"  Best Score: {model_summary['best_score']:.4f}")
        print(f"  Best Params: {model_summary['best_params']}")
    
    print(f"\n📈 Overall Test Performance:")
    print(f"  Test Score Mean: {summary['test_score_mean']:.4f}")
    print(f"  Test Score Std: {summary['test_score_std']:.4f}")
    
    # Step 9: Save results
    print("\n💾 Step 9: Saving results...")
    
    output_dir = Path("results/tuning/example2")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    result.save(str(output_dir / "engine_tuning_result.json"))
    print(f"✅ Saved results to {output_dir / 'engine_tuning_result.json'}")
    
    result.to_html_report(str(output_dir / "engine_tuning_report.html"))
    print(f"✅ Generated HTML report at {output_dir / 'engine_tuning_report.html'}")
    
    print("\n" + "="*80)
    print("✅ EXAMPLE 2 COMPLETE")
    print("="*80)
    
    return result


# ============================================================================
# EXAMPLE 3: Model Engine Joint Tuning
# ============================================================================

def example_3_engine_joint_tuning():
    """
    Example 3: Tune all models in engine jointly (considering interactions).
    """
    print("\n" + "="*80)
    print("EXAMPLE 3: Model Engine Joint Tuning")
    print("="*80)
    
    from Quant.hyperparameter import HyperparameterTuner, create_tuning_config
    from Quant.models.implementations.ma_crossover import MovingAverageCrossoverModel
    from Quant.models.implementations.macd import MACDModel
    from Quant.backtest import create_backtest_config
    
    # Reuse data generation from previous examples
    print("\n📊 Step 1: Creating sample data...")
    
    dates = pd.date_range('2020-01-01', '2023-12-31', freq='D')
    tickers = ['AAPL', 'GOOGL', 'MSFT', 'AMZN', 'TSLA']
    
    data_list = []
    for ticker in tickers:
        np.random.seed(hash(ticker) % 2**32)
        n_days = len(dates)
        returns = np.random.normal(0.0005, 0.02, n_days)
        prices = 100 * np.exp(np.cumsum(returns))
        
        df = pd.DataFrame({
            'date': dates,
            'ticker': ticker,
            'close': prices,
            'volume': np.random.randint(1000000, 10000000, n_days),
            'open': prices * (1 + np.random.uniform(-0.01, 0.01, n_days)),
            'high': prices * (1 + np.random.uniform(0, 0.02, n_days)),
            'low': prices * (1 + np.random.uniform(-0.02, 0, n_days)),
        })
        data_list.append(df)
    
    data = pd.concat(data_list, ignore_index=True)
    data = data.set_index(['date', 'ticker'])
    
    print(f"✅ Created data: {data.shape[0]} rows, {len(tickers)} tickers")
    
    # Generate chunks
    print("\n🔄 Step 2: Generating data chunks...")
    
    from Quant.data.chunks import ChunkGenerator
    
    chunk_gen = ChunkGenerator(seed=42)
    train_tickers, test_tickers = chunk_gen.generate_chunks(tickers, 2, 0.8)
    
    train_chunks = []
    for chunk_tickers in train_tickers:
        valid_tickers = [t for t in chunk_tickers if t is not None]
        chunk_data = data.loc[data.index.get_level_values('ticker').isin(valid_tickers)]
        train_chunks.append(chunk_data)
    
    test_chunks = []
    for chunk_tickers in test_tickers:
        valid_tickers = [t for t in chunk_tickers if t is not None]
        chunk_data = data.loc[data.index.get_level_values('ticker').isin(valid_tickers)]
        test_chunks.append(chunk_data)
    
    print(f"✅ Created {len(train_chunks)} training chunks, {len(test_chunks)} test chunks")
    
    # Define engine with 2 models
    print("\n🏗️ Step 3: Defining compact engine configuration...")
    
    engine_config = {
        'execution': {
            'cache_predictions': True
        },
        'models': [
            {
                'name': 'ma_model',
                'type': 'base',
                'class_name': 'MovingAverageCrossover',
                'module': 'models.implementations.ma_crossover',
                'lookback_history': 100,
                'training_history': 252,
                'retrain_frequency': 21,
                'parameters': {
                    'fast_period': 20,
                    'slow_period': 50
                }
            },
            {
                'name': 'macd_model',
                'type': 'base',
                'class_name': 'MACDModel',
                'module': 'models.implementations.macd',
                'lookback_history': 50,
                'training_history': 252,
                'retrain_frequency': 21,
                'parameters': {
                    'short_period': 12,
                    'long_period': 26
                }
            }
        ]
    }
    
    print(f"✅ Engine configured with {len(engine_config['models'])} models")
    
    # Define smaller hyperparameter spaces for faster joint optimization
    print("\n🎯 Step 4: Defining compact hyperparameter spaces...")
    
    hyperparameter_spaces = {
        'ma_model': {
            'fast_period': {
                'type': 'categorical',
                'values': [10, 20, 30],
                'default': 20
            },
            'slow_period': {
                'type': 'categorical',
                'values': [40, 50, 60],
                'default': 50
            }
        },
        'macd_model': {
            'short_period': {
                'type': 'categorical',
                'values': [10, 12, 15],
                'default': 12
            },
            'long_period': {
                'type': 'categorical',
                'values': [24, 26, 30],
                'default': 26
            }
        }
    }
    
    print(f"✅ Defined hyperparameter spaces for {len(hyperparameter_spaces)} models")
    
    # Create tuning configuration
    print("\n⚙️ Step 5: Creating tuning configuration...")
    
    tuning_config = create_tuning_config(
        n_trials=20,  # Joint optimization explores combined space
        metric='sharpe_ratio',
        direction='maximize',
        sampler='TPESampler',
        enable_pruning=True,
        enable_early_stopping=True,
        n_jobs=1
    )
    
    print(f"✅ Configuration: {tuning_config.n_trials} trials for joint optimization")
    
    # Create backtest configuration
    print("\n💼 Step 6: Creating backtest configuration...")
    
    backtest_config = create_backtest_config(
        initial_capital=100000,
        commission_rate=0.001,
        slippage_rate=0.0005,
        position_sizing='equal_weight',
        max_positions=3,
        long_only=True
    )
    
    print("✅ Backtest configuration created")
    
    # Run joint tuning
    print("\n🚀 Step 7: Running joint engine tuning...")
    print("This optimizes all models together, considering interactions...")
    
    tuner = HyperparameterTuner(tuning_config)
    
    result = tuner.tune_engine(
        engine_config=engine_config,
        data_chunks=(train_chunks, test_chunks),
        hyperparameter_spaces=hyperparameter_spaces,
        backtest_config=backtest_config,
        tune_all_models=True  # Joint tuning
    )
    
    print("\n✅ Joint tuning complete!")
    
    # Analyze results
    print("\n📊 Step 8: Analyzing results...")
    
    summary = result.get_summary()
    
    print("\n🏆 Optimized Configuration:")
    print("-" * 80)
    
    for model_name, model_summary in summary['models'].items():
        if model_summary['best_params']:
            print(f"\n{model_name}:")
            print(f"  Best Score: {model_summary['best_score']:.4f}")
            print(f"  Optimized Params:")
            for param, value in model_summary['best_params'].items():
                print(f"    {param}: {value}")
    
    print(f"\n📈 Overall Test Performance:")
    print(f"  Test Score Mean: {summary['test_score_mean']:.4f}")
    print(f"  Test Score Std: {summary['test_score_std']:.4f}")
    
    # Save results
    print("\n💾 Step 9: Saving results...")
    
    output_dir = Path("results/tuning/example3")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    result.save(str(output_dir / "joint_tuning_result.json"))
    print(f"✅ Saved results to {output_dir / 'joint_tuning_result.json'}")
    
    result.to_html_report(str(output_dir / "joint_tuning_report.html"))
    print(f"✅ Generated HTML report at {output_dir / 'joint_tuning_report.html'}")
    
    print("\n" + "="*80)
    print("✅ EXAMPLE 3 COMPLETE")
    print("="*80)
    
    return result


# ============================================================================
# MAIN RUNNER
# ============================================================================

def run_all_examples():
    """Run all tuning examples."""
    
    print("\n" + "="*80)
    print("HYPERPARAMETER TUNING - COMPREHENSIVE EXAMPLES")
    print("="*80)
    
    print("\nThis demonstration will show:")
    print("  1. Single model hyperparameter tuning")
    print("  2. Model engine sequential tuning")
    print("  3. Model engine joint tuning")
    
    # Run examples
    results = {}
    
    try:
        print("\n\n")
        results['example1'] = example_1_single_model_tuning()
    except Exception as e:
        print(f"\n❌ Example 1 failed: {e}")
        import traceback
        traceback.print_exc()
    
    try:
        print("\n\n")
        results['example2'] = example_2_engine_sequential_tuning()
    except Exception as e:
        print(f"\n❌ Example 2 failed: {e}")
        import traceback
        traceback.print_exc()
    
    try:
        print("\n\n")
        results['example3'] = example_3_engine_joint_tuning()
    except Exception as e:
        print(f"\n❌ Example 3 failed: {e}")
        import traceback
        traceback.print_exc()
    
    # Summary
    print("\n\n" + "="*80)
    print("ALL EXAMPLES COMPLETED")
    print("="*80)
    
    print("\n📁 Results saved to:")
    print("  - results/tuning/example1/")
    print("  - results/tuning/example2/")
    print("  - results/tuning/example3/")
    
    print("\n💡 Key Takeaways:")
    print("  • Single model tuning: Good for focused optimization")
    print("  • Sequential tuning: Optimizes each model independently")
    print("  • Joint tuning: Considers model interactions (more comprehensive)")
    
    print("\n🔍 Next Steps:")
    print("  1. Open the HTML reports to visualize optimization")
    print("  2. Use optimized parameters in production models")
    print("  3. Compare sequential vs joint tuning performance")
    
    return results


if __name__ == "__main__":
    results = run_all_examples()
