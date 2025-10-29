
"""
Model Module - Complete Implementation
=======================================

Includes base classes and concrete model implementations:
- Base model framework
- Moving Average Crossover model
- Random prediction model (baseline)
- Buy-and-Hold model (baseline)
"""

from Quant.models.base import ModelBase, BaseModel, AuxiliaryModel, MetaModel
from Quant.config.types import ModelInstanceConfig
from Quant.models.factory import ModelFactory

from Quant.models.implementations.ma_crossover import MovingAverageCrossoverModel
from Quant.models.implementations.breakout import BreakoutModel
from Quant.models.implementations.macd import MACDModel
from Quant.models.implementations.random import RandomPredictionModel
from Quant.models.implementations.buy_and_hold import BuyAndHoldModel

from Quant.models.utils import create_model_from_config, save_model_config

__all__ = [
    'ModelBase',
    'BaseModel',
    'AuxiliaryModel',
    'MetaModel',
    'ModelInstanceConfig',
    'ModelFactory',
    'MovingAverageCrossoverModel',
    'BreakoutModel',
    'MACDModel',
    'RandomPredictionModel',
    'BuyAndHoldModel',
    'create_model_from_config',
    'save_model_config',
]
