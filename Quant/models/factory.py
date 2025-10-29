

"""
Model factory for creating model instances.
"""

from typing import Dict, List, Type

from Quant.models.base import ModelBase
from Quant.config.types import ModelInstanceConfig


class ModelFactory:
    """Factory for creating model instances."""
    
    _registry: Dict[str, type] = {}
    
    @classmethod
    def register(cls, name: str, model_class: type):
        """Register a model class."""
        cls._registry[name] = model_class
    
    @classmethod
    def create(cls, model_type: str, config: ModelInstanceConfig) -> ModelBase:
        """Create a model instance."""
        if model_type not in cls._registry:
            raise ValueError(f"Unknown model type: {model_type}")
        
        return cls._registry[model_type](config)
    
    @classmethod
    def list_models(cls) -> List[str]:
        """List available model types."""
        return list(cls._registry.keys())
