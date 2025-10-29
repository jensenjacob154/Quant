

"""
Buy-and-Hold Model (Baseline).
"""

# ...existing code...
import pandas as pd
from typing import Dict, Set
from datetime import datetime

from Quant.models.base import BaseModel
from Quant.config.types import ModelInstanceConfig
from Quant.models.factory import ModelFactory
from Quant.data.lazy_data import LazyDataFrame


class BuyAndHoldModel(BaseModel):
    """
    Buy-and-Hold strategy for baseline comparison.

    Always generates buy signals on first prediction, then hold signals.
    Simulates a passive investment strategy.

    Updated to accept LazyDataFrame and match BaseModel signatures.
    """

    def __init__(self, config: ModelInstanceConfig):
        super().__init__(config)

        self.model_category = 'baseline'

        # Parameters
        self.initial_buy_confidence = config.parameters.get('initial_buy_confidence', 1.0)
        self.hold_confidence = config.parameters.get('hold_confidence', 0.5)

        # Track which tickers have been "bought"
        self.positions: Set[str] = set()
        self.first_prediction = True

    def _train_implementation(self, data: LazyDataFrame,
                              start_date: datetime, end_date: datetime) -> None:
        """
        Buy-and-hold doesn't need training.
        Signature uses LazyDataFrame to be consistent with BaseModel.
        """
        self.logger.info("Buy-and-hold model initialized")

    def _predict_implementation(self, data: LazyDataFrame,
                                date: datetime) -> pd.DataFrame:
        """
        Generate buy-and-hold predictions.

        First prediction: Buy all tickers
        Subsequent predictions: Hold all tickers
        """
        if date not in data.index.get_level_values(0):
            return pd.DataFrame(columns=['signal', 'confidence'])

        tickers = data.loc[date].index.tolist()

        signals = []
        confidences = []

        for ticker in tickers:
            if ticker not in self.positions:
                # First time seeing this ticker - buy
                signals.append(1)
                confidences.append(self.initial_buy_confidence)
                self.positions.add(ticker)
            else:
                # Already holding - continue holding
                signals.append(0)
                confidences.append(self.hold_confidence)

        result = pd.DataFrame({
            'signal': signals,
            'confidence': confidences
        }, index=tickers)

        self.first_prediction = False

        return result

    def get_hyperparameter_space(self) -> Dict:
        """Define hyperparameter search space."""
        return {
            'initial_buy_confidence': {
                'type': 'float',
                'range': [0.8, 1.0],
                'default': 1.0,
                'description': 'Confidence for initial buy signals'
            },
            'hold_confidence': {
                'type': 'float',
                'range': [0.3, 0.7],
                'default': 0.5,
                'description': 'Confidence for hold signals'
            }
        }

    def _get_model_state(self) -> Dict:
        """Get model state."""
        return {
            'initial_buy_confidence': self.initial_buy_confidence,
            'hold_confidence': self.hold_confidence,
            'positions': list(self.positions),
            'first_prediction': self.first_prediction
        }

    def _set_model_state(self, state: Dict) -> None:
        """Set model state."""
        self.initial_buy_confidence = state.get('initial_buy_confidence', 1.0)
        self.hold_confidence = state.get('hold_confidence', 0.5)
        self.positions = set(state.get('positions', []))
        self.first_prediction = state.get('first_prediction', True)


# Register the model
ModelFactory.register('BuyAndHold', BuyAndHoldModel)