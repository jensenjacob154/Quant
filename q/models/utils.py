

"""
Model utility functions.
"""

import yaml
from typing import Dict
from pathlib import Path

from Quant.models.base import ModelBase
from Quant.config.types import ModelInstanceConfig
from Quant.models.factory import ModelFactory


def create_model_from_config(config_path: str) -> ModelBase:
    """
    Create a model from a YAML config file.
    
    Args:
        config_path: Path to YAML config file
        
    Returns:
        Instantiated model
    """
    config_path = Path(config_path)
    
    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)
    
    # Create ModelInstanceConfig
    model_config = ModelInstanceConfig(**config_dict)
    
    # Create model using factory
    model_class = config_dict['class_name']
    return ModelFactory.create(model_class, model_config)


def save_model_config(model: ModelBase, output_path: str) -> None:
    """
    Save model configuration to YAML file.
    
    Args:
        model: Model instance
        output_path: Path to save config
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    config = model.get_config()
    
    with open(output_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
