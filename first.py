# Example 1: Create engine from config file
from Quant.model_engine import ModelEngine, create_engine_from_config
from Quant.config.manager import ConfigManager

# Option A: Direct instantiation
engine = ModelEngine.from_config_file('configs/engine_multi.yaml')
engine.load_models_from_engine_config()

# Option B: Using utility function
engine = create_engine_from_config('configs/engine_multi.yaml')

# View engine summary
print(engine.get_summary())

# Visualize dependencies
engine.visualize_dependency_graph('outputs/dependency_graph.dot')


# Example 2: Manual model addition with config
from Quant.models.implementations.macd import MACDModel

config_manager = ConfigManager()
engine = ModelEngine(config_manager=config_manager)

# Add model from config file
model_config = config_manager.load_config_as_dataclass('models/macd_model.yaml')
model = MACDModel(model_config)
engine.add_model('macd_model', model, config=model_config)


# Example 3: Load engine state with all configs
engine = ModelEngine.from_config_file('configs/engine_multi.yaml')
engine.load_engine_state('models/states/multi_strategy/20240115')

# Engine now has all models loaded with their saved states


# Example 4: Update and save engine config
engine = ModelEngine.from_config_file('configs/engine_simple.yaml')

# Update configuration
engine.update_engine_config(
    execution={'parallel_models': True, 'cache': {'enabled': True, 'max_size': 2000}}
)

# Save updated config
engine.save_engine_config('configs/engine_simple_updated.yaml')


# Example 5: Train and predict with full config management
from Quant.data.lazy_data import LazyDataFrame
from datetime import datetime

# Load engine
engine = create_engine_from_config('configs/engine_multi.yaml')

# Load data
data = LazyDataFrame(...)  # Your data source

# Train all models
engine.train(
    data,
    start_date=datetime(2020, 1, 1),
    end_date=datetime(2023, 12, 31)
)

# Make predictions
predictions = engine.predict(
    data,
    date=datetime(2024, 1, 15),
    allow_retrain=True
)

# Access individual model predictions
macd_predictions = predictions['macd_trend']
ensemble_predictions = predictions['meta_ensemble']

# Save complete state
engine.save_engine_state('models/states/multi_strategy/20240115')


# Example 6: Compare different engine configurations
engine1 = create_engine_from_config('configs/engine_v1.yaml')
engine2 = create_engine_from_config('configs/engine_v2.yaml')

# Run both
results1 = engine1.predict_sequence(data, dates)
results2 = engine2.predict_sequence(data, dates)

# Compare
from Quant.model_engine import compare_engine_results
comparison = compare_engine_results(results1, results2)
print(comparison)


# Example 7: Create engine config programmatically
from Quant.config.types import EngineConfig, ModelInstanceConfig

# Define models
model1_config = ModelInstanceConfig(
    name='macd_model',
    type='base',
    category='trend_following',
    class_name='MACDModel',
    module='models.trend.macd',
    lookback_history=50,
    training_history=252,
    retrain_frequency=21,
    parameters={'short_period': 12, 'long_period': 26}
)

# Create engine config
engine_config = EngineConfig(
    name='programmatic_engine',
    version='1.0.0',
    description='Engine created programmatically',
    models=[model1_config.__dict__],
    features=['close', 'volume', 'EMA_12', 'EMA_26']
)

# Save config
config_manager = ConfigManager()
config_manager.save_config(engine_config, 'configs/programmatic_engine.yaml')

# Load and use
engine = create_engine_from_config('configs/programmatic_engine.yaml')
