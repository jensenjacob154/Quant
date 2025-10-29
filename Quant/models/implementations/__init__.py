

"""
Concrete model implementations.
"""

from Quant.models.implementations.ma_crossover import MovingAverageCrossoverModel
from Quant.models.implementations.breakout import BreakoutModel
from Quant.models.implementations.macd import MACDModel
from Quant.models.implementations.random import RandomPredictionModel
from Quant.models.implementations.buy_and_hold import BuyAndHoldModel

__all__ = [
    'MovingAverageCrossoverModel',
    'BreakoutModel',
    'MACDModel',
    'RandomPredictionModel',
    'BuyAndHoldModel',
]
