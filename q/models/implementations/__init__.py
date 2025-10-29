

"""
Concrete model implementations.
"""

from Quant.models.implementations.ma_crossover import MovingAverageCrossoverModel
from Quant.models.implementations.random import RandomPredictionModel
from Quant.models.implementations.buy_and_hold import BuyAndHoldModel

__all__ = [
    'MovingAverageCrossoverModel',
    'RandomPredictionModel',
    'BuyAndHoldModel',
]
