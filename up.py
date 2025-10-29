from zipper import *

inc_list = ["config", "data", "models", "metrics.py", "model_engine.py", "visualizer.py", "backtest.py", "hyperparameter.py", "feature_engine.py"]


inc_list = ["config", "model_engine.py", "models/base.py"]

# Collapse:
collapse_module(
    base_path="Quant",
    includes=inc_list,
    output_path="collapsed_package.py"
)
