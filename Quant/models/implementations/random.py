

"""
Random Prediction Model (Baseline).
"""

# ...existing code...
import numpy as np
import pandas as pd
from typing import Dict
from datetime import datetime

from Quant.models.base import BaseModel
from Quant.config.types import ModelInstanceConfig
from Quant.models.factory import ModelFactory
from Quant.data.lazy_data import LazyDataFrame


class RandomPredictionModel(BaseModel):
    """
    Random prediction model for baseline comparison.

    Generates random buy/sell/hold signals with configurable probabilities.
    Useful for establishing a baseline performance level.
    """

    def __init__(self, config: ModelInstanceConfig):
        super().__init__(config)

        self.model_category = 'baseline'

        # Parameters
        self.buy_prob = config.parameters.get('buy_prob', 0.3)
        self.sell_prob = config.parameters.get('sell_prob', 0.3)
        self.hold_prob = config.parameters.get('hold_prob', 0.4)
        self.random_seed = config.parameters.get('random_seed', None)

        # Initialize random state
        self.rng = np.random.RandomState(self.random_seed)

        # Normalize probabilities
        total = self.buy_prob + self.sell_prob + self.hold_prob
        self.buy_prob /= total
        self.sell_prob /= total
        self.hold_prob /= total

    def _train_implementation(self, data: LazyDataFrame,
                              start_date: datetime, end_date: datetime) -> None:
        """
        Random model doesn't need training.
        Kept signature compatible with BaseModel (LazyDataFrame).
        """
        self.logger.info(
            f"Random model initialized: buy={self.buy_prob:.2f}, "
            f"sell={self.sell_prob:.2f}, hold={self.hold_prob:.2f}"
        )

    def _predict_implementation(self, data: LazyDataFrame,
                                date: datetime) -> pd.DataFrame:
        """
        Generate random predictions. Accepts LazyDataFrame to match BaseModel.
        """
        if date not in data.index.get_level_values(0):
            return pd.DataFrame(columns=['signal', 'confidence'])

        tickers = data.loc[date].index.tolist()
        n_tickers = len(tickers)

        # Generate random signals
        signals = self.rng.choice(
            [-1, 0, 1],
            size=n_tickers,
            p=[self.sell_prob, self.hold_prob, self.buy_prob]
        )

        # Generate random confidences (uniform between 0.3 and 0.7)
        confidences = self.rng.uniform(0.3, 0.7, size=n_tickers)

        result = pd.DataFrame({
            'signal': signals,
            'confidence': confidences
        }, index=tickers)

        return result

    def get_hyperparameter_space(self) -> Dict:
        """Define hyperparameter search space."""
        return {
            'buy_prob': {
                'type': 'float',
                'range': [0.1, 0.5],
                'default': 0.3,
                'description': 'Probability of buy signal'
            },
            'sell_prob': {
                'type': 'float',
                'range': [0.1, 0.5],
                'default': 0.3,
                'description': 'Probability of sell signal'
            },
            'random_seed': {
                'type': 'int',
                'range': [0, 10000],
                'default': 42,
                'description': 'Random seed for reproducibility'
            }
        }

    def _get_model_state(self) -> Dict:
        """Get model state."""
        return {
            'buy_prob': self.buy_prob,
            'sell_prob': self.sell_prob,
            'hold_prob': self.hold_prob,
            'random_seed': self.random_seed,
            'rng_state': self.rng.get_state()
        }

    def _set_model_state(self, state: Dict) -> None:
        """Set model state."""
        self.buy_prob = state.get('buy_prob', 0.3)
        self.sell_prob = state.get('sell_prob', 0.3)
        self.hold_prob = state.get('hold_prob', 0.4)
        self.random_seed = state.get('random_seed')

        if 'rng_state' in state:
            self.rng.set_state(state['rng_state'])


# Register the model
ModelFactory.register('RandomPrediction', RandomPredictionModel)
# ...existing code...