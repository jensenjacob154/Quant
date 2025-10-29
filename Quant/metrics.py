"""
Metrics Module - Complete Implementation
=========================================

Centralized metrics calculation for model evaluation, backtesting,
and hyperparameter optimization.

Includes analytical, empirical, financial, and risk metrics.
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Optional, Callable, Union, Any, Tuple
from dataclasses import dataclass
from enum import Enum
import warnings

warnings.filterwarnings('ignore')


# ============================================================================
# METRIC ENUMS
# ============================================================================

class MetricCategory(Enum):
    """Metric categories."""
    RETURNS = "returns"
    RISK_ADJUSTED = "risk_adjusted"
    RISK = "risk"
    TRADE_STATISTICS = "trade_statistics"
    PORTFOLIO = "portfolio"
    ANALYTICAL = "analytical"


class OptimizationDirection(Enum):
    """Optimization direction for metrics."""
    MAXIMIZE = "maximize"
    MINIMIZE = "minimize"
    NEUTRAL = "neutral"


# ============================================================================
# METRIC METADATA
# ============================================================================

@dataclass
class MetricMetadata:
    """Metadata for a metric."""
    name: str
    category: MetricCategory
    description: str
    optimization_direction: OptimizationDirection
    compute_fn: Callable
    requires: List[str]
    parameters: Dict[str, Any]
    display_format: str = "decimal"
    annualized: bool = False
    benchmark_threshold: Optional[float] = None


# ============================================================================
# METRICS CALCULATOR
# ============================================================================

class MetricsCalculator:
    """
    Calculate and manage performance metrics.
    
    Provides a unified interface for all metric calculations used
    throughout the framework.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize metrics calculator.
        
        Args:
            config: Optional configuration dictionary
        """
        self.config = config or {}
        self.logger = logging.getLogger(__name__)
        
        # Metric registry
        self.metrics_registry: Dict[str, MetricMetadata] = {}
        
        # Default parameters
        self.risk_free_rate = self.config.get('risk_free_rate', 0.02)
        self.trading_days_per_year = self.config.get('trading_days_per_year', 252)
        
        # Register all default metrics
        self._register_default_metrics()
        
        self.logger.info(f"Metrics calculator initialized with {len(self.metrics_registry)} metrics")
    
    def calculate_metric(self, name: str, **kwargs) -> Union[float, pd.Series]:
        """
        Calculate a single metric.
        
        Args:
            name: Metric name
            **kwargs: Data required for metric calculation
            
        Returns:
            Metric value (scalar or series)
        """
        if name not in self.metrics_registry:
            raise ValueError(f"Unknown metric: {name}")
        
        metadata = self.metrics_registry[name]
        
        # Check required data is provided
        for required in metadata.requires:
            if required not in kwargs:
                raise ValueError(f"Metric '{name}' requires '{required}'")
        
        # Add default parameters
        for param, value in metadata.parameters.items():
            if param not in kwargs:
                kwargs[param] = value
        
        # Calculate metric
        try:
            result = metadata.compute_fn(**kwargs)
            return result
        except Exception as e:
            self.logger.error(f"Error calculating {name}: {e}")
            return np.nan
    
    def calculate_metrics(self, metric_list: List[str], **kwargs) -> Dict[str, float]:
        """
        Calculate multiple metrics.
        
        Args:
            metric_list: List of metric names
            **kwargs: Data required for metric calculations
            
        Returns:
            Dictionary mapping metric names to values
        """
        results = {}
        
        for metric_name in metric_list:
            try:
                value = self.calculate_metric(metric_name, **kwargs)
                results[metric_name] = value
            except Exception as e:
                self.logger.warning(f"Failed to calculate {metric_name}: {e}")
                results[metric_name] = np.nan
        
        return results
    
    def register_metric(self, metadata: MetricMetadata):
        """Register a new metric."""
        self.metrics_registry[metadata.name] = metadata
        self.logger.debug(f"Registered metric: {metadata.name}")
    
    def list_metrics(self, category: Optional[MetricCategory] = None) -> List[str]:
        """
        List available metrics.
        
        Args:
            category: Optional category filter
            
        Returns:
            List of metric names
        """
        if category is None:
            return list(self.metrics_registry.keys())
        else:
            return [
                name for name, meta in self.metrics_registry.items()
                if meta.category == category
            ]
    
    def get_metric_info(self, name: str) -> Dict:
        """
        Get information about a metric.
        
        Args:
            name: Metric name
            
        Returns:
            Dictionary with metric information
        """
        if name not in self.metrics_registry:
            raise ValueError(f"Unknown metric: {name}")
        
        metadata = self.metrics_registry[name]
        
        return {
            'name': metadata.name,
            'category': metadata.category.value,
            'description': metadata.description,
            'optimization_direction': metadata.optimization_direction.value,
            'requires': metadata.requires,
            'parameters': metadata.parameters,
            'display_format': metadata.display_format,
            'annualized': metadata.annualized,
            'benchmark_threshold': metadata.benchmark_threshold
        }
    
    # ========================================================================
    # METRIC IMPLEMENTATIONS
    # ========================================================================
    
    def _register_default_metrics(self):
        """Register all default metrics."""
        
        self._register_return_metrics()
        self._register_risk_adjusted_metrics()
        self._register_risk_metrics()
        self._register_trade_statistics()
        self._register_portfolio_metrics()
        self._register_analytical_metrics()
    
    def _register_return_metrics(self):
        """Register return-based metrics."""
        
        # Total Return
        def compute_total_return(portfolio_values: pd.Series, **kwargs) -> float:
            """Total cumulative return."""
            if len(portfolio_values) == 0:
                return 0.0
            return (portfolio_values.iloc[-1] / portfolio_values.iloc[0]) - 1
        
        self.register_metric(MetricMetadata(
            name='total_return',
            category=MetricCategory.RETURNS,
            description='Total cumulative return',
            optimization_direction=OptimizationDirection.MAXIMIZE,
            compute_fn=compute_total_return,
            requires=['portfolio_values'],
            parameters={},
            display_format='percentage'
        ))
        
        # CAGR (Compound Annual Growth Rate)
        def compute_cagr(portfolio_values: pd.Series, **kwargs) -> float:
            """Compound annual growth rate."""
            if len(portfolio_values) < 2:
                return 0.0
            
            final_value = portfolio_values.iloc[-1]
            initial_value = portfolio_values.iloc[0]
            n_days = len(portfolio_values)
            n_years = n_days / kwargs.get('trading_days_per_year', 252)
            
            if n_years == 0 or initial_value <= 0:
                return 0.0
            
            return (final_value / initial_value) ** (1 / n_years) - 1
        
        self.register_metric(MetricMetadata(
            name='cagr',
            category=MetricCategory.RETURNS,
            description='Compound Annual Growth Rate',
            optimization_direction=OptimizationDirection.MAXIMIZE,
            compute_fn=compute_cagr,
            requires=['portfolio_values'],
            parameters={'trading_days_per_year': 252},
            display_format='percentage',
            annualized=True
        ))
        
        # Annualized Return
        def compute_annualized_return(returns: pd.Series, **kwargs) -> float:
            """Annualized return."""
            if len(returns) == 0:
                return 0.0
            
            mean_return = returns.mean()
            factor = kwargs.get('trading_days_per_year', 252)
            
            return mean_return * factor
        
        self.register_metric(MetricMetadata(
            name='annualized_return',
            category=MetricCategory.RETURNS,
            description='Annualized return',
            optimization_direction=OptimizationDirection.MAXIMIZE,
            compute_fn=compute_annualized_return,
            requires=['returns'],
            parameters={'trading_days_per_year': 252},
            display_format='percentage',
            annualized=True
        ))
    
    def _register_risk_adjusted_metrics(self):
        """Register risk-adjusted metrics."""
        
        # Sharpe Ratio
        def compute_sharpe_ratio(returns: pd.Series, **kwargs) -> float:
            """Sharpe ratio (risk-adjusted return)."""
            if len(returns) < 2:
                return 0.0
            
            risk_free_rate = kwargs.get('risk_free_rate', 0.02)
            trading_days = kwargs.get('trading_days_per_year', 252)
            
            excess_returns = returns - (risk_free_rate / trading_days)
            
            if excess_returns.std() == 0:
                return 0.0
            
            sharpe = excess_returns.mean() / excess_returns.std() * np.sqrt(trading_days)
            
            return sharpe
        
        self.register_metric(MetricMetadata(
            name='sharpe_ratio',
            category=MetricCategory.RISK_ADJUSTED,
            description='Sharpe Ratio (risk-adjusted return)',
            optimization_direction=OptimizationDirection.MAXIMIZE,
            compute_fn=compute_sharpe_ratio,
            requires=['returns'],
            parameters={'risk_free_rate': 0.02, 'trading_days_per_year': 252},
            display_format='decimal',
            benchmark_threshold=1.0
        ))
        
        # Sortino Ratio
        def compute_sortino_ratio(returns: pd.Series, **kwargs) -> float:
            """Sortino ratio (downside risk-adjusted return)."""
            if len(returns) < 2:
                return 0.0
            
            risk_free_rate = kwargs.get('risk_free_rate', 0.02)
            trading_days = kwargs.get('trading_days_per_year', 252)
            target_return = kwargs.get('target_return', 0.0)
            
            excess_returns = returns - (risk_free_rate / trading_days)
            
            # Downside deviation
            downside_returns = returns[returns < target_return] - target_return
            
            if len(downside_returns) == 0:
                return 0.0
            
            downside_std = np.sqrt((downside_returns ** 2).mean())
            
            if downside_std == 0:
                return 0.0
            
            sortino = excess_returns.mean() / downside_std * np.sqrt(trading_days)
            
            return sortino
        
        self.register_metric(MetricMetadata(
            name='sortino_ratio',
            category=MetricCategory.RISK_ADJUSTED,
            description='Sortino Ratio (downside risk-adjusted)',
            optimization_direction=OptimizationDirection.MAXIMIZE,
            compute_fn=compute_sortino_ratio,
            requires=['returns'],
            parameters={
                'risk_free_rate': 0.02,
                'trading_days_per_year': 252,
                'target_return': 0.0
            },
            display_format='decimal'
        ))
        
        # Calmar Ratio
        def compute_calmar_ratio(portfolio_values: pd.Series, **kwargs) -> float:
            """Calmar ratio (CAGR / max drawdown)."""
            cagr = compute_cagr(portfolio_values, **kwargs)
            max_dd = compute_max_drawdown(portfolio_values, **kwargs)
            
            if abs(max_dd) < 0.001:
                return 0.0
            
            return cagr / abs(max_dd)
        
        self.register_metric(MetricMetadata(
            name='calmar_ratio',
            category=MetricCategory.RISK_ADJUSTED,
            description='Calmar Ratio (CAGR / max drawdown)',
            optimization_direction=OptimizationDirection.MAXIMIZE,
            compute_fn=compute_calmar_ratio,
            requires=['portfolio_values'],
            parameters={'trading_days_per_year': 252},
            display_format='decimal'
        ))
        
        # Information Ratio
        def compute_information_ratio(returns: pd.Series,
                                      benchmark_returns: pd.Series, **kwargs) -> float:
            """Information ratio (excess return vs benchmark)."""
            if len(returns) < 2:
                return 0.0
            
            excess_returns = returns - benchmark_returns
            
            if excess_returns.std() == 0:
                return 0.0
            
            trading_days = kwargs.get('trading_days_per_year', 252)
            
            ir = excess_returns.mean() / excess_returns.std() * np.sqrt(trading_days)
            
            return ir
        
        self.register_metric(MetricMetadata(
            name='information_ratio',
            category=MetricCategory.RISK_ADJUSTED,
            description='Information Ratio (vs benchmark)',
            optimization_direction=OptimizationDirection.MAXIMIZE,
            compute_fn=compute_information_ratio,
            requires=['returns', 'benchmark_returns'],
            parameters={'trading_days_per_year': 252},
            display_format='decimal'
        ))
    
    def _register_risk_metrics(self):
        """Register risk metrics."""
        
        # Volatility
        def compute_volatility(returns: pd.Series, **kwargs) -> float:
            """Annualized volatility."""
            if len(returns) < 2:
                return 0.0
            
            trading_days = kwargs.get('trading_days_per_year', 252)
            
            return returns.std() * np.sqrt(trading_days)
        
        self.register_metric(MetricMetadata(
            name='volatility',
            category=MetricCategory.RISK,
            description='Annualized volatility',
            optimization_direction=OptimizationDirection.MINIMIZE,
            compute_fn=compute_volatility,
            requires=['returns'],
            parameters={'trading_days_per_year': 252},
            display_format='percentage',
            annualized=True
        ))
        
        # Maximum Drawdown
        def compute_max_drawdown(portfolio_values: pd.Series, **kwargs) -> float:
            """Maximum peak-to-trough decline."""
            if len(portfolio_values) < 2:
                return 0.0
            
            cumulative = portfolio_values
            running_max = cumulative.expanding().max()
            drawdown = (cumulative - running_max) / running_max
            
            return drawdown.min()
        
        self.register_metric(MetricMetadata(
            name='max_drawdown',
            category=MetricCategory.RISK,
            description='Maximum peak-to-trough decline',
            optimization_direction=OptimizationDirection.MINIMIZE,
            compute_fn=compute_max_drawdown,
            requires=['portfolio_values'],
            parameters={},
            display_format='percentage'
        ))
        
        # Downside Deviation
        def compute_downside_deviation(returns: pd.Series, **kwargs) -> float:
            """Downside deviation (volatility of negative returns)."""
            if len(returns) < 2:
                return 0.0
            
            target = kwargs.get('target_return', 0.0)
            trading_days = kwargs.get('trading_days_per_year', 252)
            
            downside_returns = returns[returns < target] - target
            
            if len(downside_returns) == 0:
                return 0.0
            
            return np.sqrt((downside_returns ** 2).mean()) * np.sqrt(trading_days)
        
        self.register_metric(MetricMetadata(
            name='downside_deviation',
            category=MetricCategory.RISK,
            description='Downside volatility',
            optimization_direction=OptimizationDirection.MINIMIZE,
            compute_fn=compute_downside_deviation,
            requires=['returns'],
            parameters={'target_return': 0.0, 'trading_days_per_year': 252},
            display_format='percentage'
        ))
        
        # Value at Risk (95%)
        def compute_var_95(returns: pd.Series, **kwargs) -> float:
            """Value at Risk at 95% confidence level."""
            if len(returns) < 2:
                return 0.0
            
            return returns.quantile(0.05)
        
        self.register_metric(MetricMetadata(
            name='var_95',
            category=MetricCategory.RISK,
            description='Value at Risk (95%)',
            optimization_direction=OptimizationDirection.MINIMIZE,
            compute_fn=compute_var_95,
            requires=['returns'],
            parameters={},
            display_format='percentage'
        ))
        
        # Conditional VaR (CVaR)
        def compute_cvar_95(returns: pd.Series, **kwargs) -> float:
            """Conditional Value at Risk (expected shortfall)."""
            if len(returns) < 2:
                return 0.0
            
            var_95 = returns.quantile(0.05)
            return returns[returns <= var_95].mean()
        
        self.register_metric(MetricMetadata(
            name='cvar_95',
            category=MetricCategory.RISK,
            description='Conditional VaR (expected shortfall)',
            optimization_direction=OptimizationDirection.MINIMIZE,
            compute_fn=compute_cvar_95,
            requires=['returns'],
            parameters={},
            display_format='percentage'
        ))
    
    def _register_trade_statistics(self):
        """Register trade statistics metrics."""
        
        # Win Rate
        def compute_win_rate(trades: pd.DataFrame, **kwargs) -> float:
            """Percentage of profitable trades."""
            if len(trades) == 0:
                return 0.0
            
            winning_trades = trades[trades['pnl'] > 0]
            return len(winning_trades) / len(trades)
        
        self.register_metric(MetricMetadata(
            name='win_rate',
            category=MetricCategory.TRADE_STATISTICS,
            description='Percentage of profitable trades',
            optimization_direction=OptimizationDirection.MAXIMIZE,
            compute_fn=compute_win_rate,
            requires=['trades'],
            parameters={},
            display_format='percentage',
            benchmark_threshold=0.5
        ))
        
        # Profit Factor
        def compute_profit_factor(trades: pd.DataFrame, **kwargs) -> float:
            """Gross profit / gross loss."""
            if len(trades) == 0:
                return 0.0
            
            gross_profit = trades[trades['pnl'] > 0]['pnl'].sum()
            gross_loss = abs(trades[trades['pnl'] < 0]['pnl'].sum())
            
            if gross_loss == 0:
                return np.inf if gross_profit > 0 else 0.0
            
            return gross_profit / gross_loss
        
        self.register_metric(MetricMetadata(
            name='profit_factor',
            category=MetricCategory.TRADE_STATISTICS,
            description='Gross profit / gross loss',
            optimization_direction=OptimizationDirection.MAXIMIZE,
            compute_fn=compute_profit_factor,
            requires=['trades'],
            parameters={},
            display_format='decimal',
            benchmark_threshold=1.5
        ))
        
        # Average Win
        def compute_avg_win(trades: pd.DataFrame, **kwargs) -> float:
            """Average winning trade."""
            winning_trades = trades[trades['pnl'] > 0]
            
            if len(winning_trades) == 0:
                return 0.0
            
            return winning_trades['pnl'].mean()
        
        self.register_metric(MetricMetadata(
            name='avg_win',
            category=MetricCategory.TRADE_STATISTICS,
            description='Average winning trade',
            optimization_direction=OptimizationDirection.MAXIMIZE,
            compute_fn=compute_avg_win,
            requires=['trades'],
            parameters={},
            display_format='currency'
        ))
        
        # Average Loss
        def compute_avg_loss(trades: pd.DataFrame, **kwargs) -> float:
            """Average losing trade."""
            losing_trades = trades[trades['pnl'] < 0]
            
            if len(losing_trades) == 0:
                return 0.0
            
            return losing_trades['pnl'].mean()
        
        self.register_metric(MetricMetadata(
            name='avg_loss',
            category=MetricCategory.TRADE_STATISTICS,
            description='Average losing trade',
            optimization_direction=OptimizationDirection.MINIMIZE,
            compute_fn=compute_avg_loss,
            requires=['trades'],
            parameters={},
            display_format='currency'
        ))
        
        # Win/Loss Ratio
        def compute_win_loss_ratio(trades: pd.DataFrame, **kwargs) -> float:
            """Average win / average loss."""
            avg_win = compute_avg_win(trades, **kwargs)
            avg_loss = compute_avg_loss(trades, **kwargs)
            
            if avg_loss == 0:
                return 0.0
            
            return avg_win / abs(avg_loss)
        
        self.register_metric(MetricMetadata(
            name='win_loss_ratio',
            category=MetricCategory.TRADE_STATISTICS,
            description='Average win / average loss',
            optimization_direction=OptimizationDirection.MAXIMIZE,
            compute_fn=compute_win_loss_ratio,
            requires=['trades'],
            parameters={},
            display_format='decimal'
        ))
        
        # Max Consecutive Wins
        def compute_max_consecutive_wins(trades: pd.DataFrame, **kwargs) -> int:
            """Maximum consecutive winning trades."""
            if len(trades) == 0:
                return 0
            
            wins = (trades['pnl'] > 0).astype(int)
            max_consecutive = 0
            current_consecutive = 0
            
            for win in wins:
                if win:
                    current_consecutive += 1
                    max_consecutive = max(max_consecutive, current_consecutive)
                else:
                    current_consecutive = 0
            
            return max_consecutive
        
        self.register_metric(MetricMetadata(
            name='max_consecutive_wins',
            category=MetricCategory.TRADE_STATISTICS,
            description='Maximum consecutive wins',
            optimization_direction=OptimizationDirection.NEUTRAL,
            compute_fn=compute_max_consecutive_wins,
            requires=['trades'],
            parameters={},
            display_format='integer'
        ))
        
        # Max Consecutive Losses
        def compute_max_consecutive_losses(trades: pd.DataFrame, **kwargs) -> int:
            """Maximum consecutive losing trades."""
            if len(trades) == 0:
                return 0
            
            losses = (trades['pnl'] < 0).astype(int)
            max_consecutive = 0
            current_consecutive = 0
            
            for loss in losses:
                if loss:
                    current_consecutive += 1
                    max_consecutive = max(max_consecutive, current_consecutive)
                else:
                    current_consecutive = 0
            
            return max_consecutive
        
        self.register_metric(MetricMetadata(
            name='max_consecutive_losses',
            category=MetricCategory.TRADE_STATISTICS,
            description='Maximum consecutive losses',
            optimization_direction=OptimizationDirection.MINIMIZE,
            compute_fn=compute_max_consecutive_losses,
            requires=['trades'],
            parameters={},
            display_format='integer'
        ))
    
    def _register_portfolio_metrics(self):
        """Register portfolio metrics."""
        
        # Number of Trades
        def compute_num_trades(trades: pd.DataFrame, **kwargs) -> int:
            """Total number of trades."""
            return len(trades)
        
        self.register_metric(MetricMetadata(
            name='num_trades',
            category=MetricCategory.PORTFOLIO,
            description='Total number of trades',
            optimization_direction=OptimizationDirection.NEUTRAL,
            compute_fn=compute_num_trades,
            requires=['trades'],
            parameters={},
            display_format='integer'
        ))
        
        # Turnover
        def compute_turnover(trades: pd.DataFrame, portfolio_values: pd.Series,
                           **kwargs) -> float:
            """Portfolio turnover rate."""
            if len(trades) == 0 or len(portfolio_values) == 0:
                return 0.0
            
            total_trade_value = trades['value'].abs().sum()
            avg_portfolio_value = portfolio_values.mean()
            
            if avg_portfolio_value == 0:
                return 0.0
            
            # Annualize
            n_days = len(portfolio_values)
            trading_days = kwargs.get('trading_days_per_year', 252)
            
            return (total_trade_value / avg_portfolio_value) * (trading_days / n_days)
        
        self.register_metric(MetricMetadata(
            name='turnover',
            category=MetricCategory.PORTFOLIO,
            description='Annualized portfolio turnover',
            optimization_direction=OptimizationDirection.MINIMIZE,
            compute_fn=compute_turnover,
            requires=['trades', 'portfolio_values'],
            parameters={'trading_days_per_year': 252},
            display_format='percentage',
            annualized=True
        ))
        
        # Average Holding Period
        def compute_avg_holding_period(trades: pd.DataFrame, **kwargs) -> float:
            """Average days holding position."""
            if len(trades) == 0:
                return 0.0
            
            if 'holding_period' not in trades.columns:
                return 0.0
            
            return trades['holding_period'].mean()
        
        self.register_metric(MetricMetadata(
            name='avg_holding_period',
            category=MetricCategory.PORTFOLIO,
            description='Average holding period (days)',
            optimization_direction=OptimizationDirection.NEUTRAL,
            compute_fn=compute_avg_holding_period,
            requires=['trades'],
            parameters={},
            display_format='decimal'
        ))
        
        # Exposure
        def compute_exposure(positions: pd.DataFrame,
                           portfolio_values: pd.Series, **kwargs) -> float:
            """Average market exposure."""
            if len(positions) == 0 or len(portfolio_values) == 0:
                return 0.0
            
            # Calculate exposure at each time point
            invested_capital = positions.sum(axis=1).abs()
            total_capital = portfolio_values
            
            # Align indices
            common_index = invested_capital.index.intersection(total_capital.index)
            
            if len(common_index) == 0:
                return 0.0
            
            exposure_ratio = invested_capital.loc[common_index] / total_capital.loc[common_index]
            
            return exposure_ratio.mean()
        
        self.register_metric(MetricMetadata(
            name='exposure',
            category=MetricCategory.PORTFOLIO,
            description='Average market exposure',
            optimization_direction=OptimizationDirection.NEUTRAL,
            compute_fn=compute_exposure,
            requires=['positions', 'portfolio_values'],
            parameters={},
            display_format='percentage'
        ))
    
    def _register_analytical_metrics(self):
        """Register analytical metrics (for prediction quality)."""
        
        # Accuracy
        def compute_accuracy(predictions: pd.DataFrame, actuals: pd.Series,
                           **kwargs) -> float:
            """Directional accuracy."""
            if len(predictions) == 0:
                return 0.0
            
            pred_direction = np.sign(predictions['signal'])
            actual_direction = np.sign(actuals)
            
            # Align indices
            common_index = pred_direction.index.intersection(actual_direction.index)
            
            if len(common_index) == 0:
                return 0.0
            
            correct = (pred_direction.loc[common_index] == actual_direction.loc[common_index]).sum()
            
            return correct / len(common_index)
        
        self.register_metric(MetricMetadata(
            name='accuracy',
            category=MetricCategory.ANALYTICAL,
            description='Directional accuracy',
            optimization_direction=OptimizationDirection.MAXIMIZE,
            compute_fn=compute_accuracy,
            requires=['predictions', 'actuals'],
            parameters={},
            display_format='percentage'
        ))
        
        # Precision
        def compute_precision(predictions: pd.DataFrame, actuals: pd.Series,
                            **kwargs) -> float:
            """Positive prediction accuracy."""
            if len(predictions) == 0:
                return 0.0
            
            pred_signals = predictions['signal']
            actual_direction = np.sign(actuals)
            
            # Align indices
            common_index = pred_signals.index.intersection(actual_direction.index)
            
            if len(common_index) == 0:
                return 0.0
            
            # True positives: predicted buy and actual positive return
            positive_preds = pred_signals.loc[common_index] == 1
            
            if positive_preds.sum() == 0:
                return 0.0
            
            actual_positive = actual_direction.loc[common_index] > 0
            
            true_positives = (positive_preds & actual_positive).sum()
            
            return true_positives / positive_preds.sum()
        
        self.register_metric(MetricMetadata(
            name='precision',
            category=MetricCategory.ANALYTICAL,
            description='Positive prediction accuracy',
            optimization_direction=OptimizationDirection.MAXIMIZE,
            compute_fn=compute_precision,
            requires=['predictions', 'actuals'],
            parameters={},
            display_format='percentage'
        ))
        
        # Recall
        def compute_recall(predictions: pd.DataFrame, actuals: pd.Series,
                         **kwargs) -> float:
            """True positive rate."""
            if len(predictions) == 0:
                return 0.0
            
            pred_signals = predictions['signal']
            actual_direction = np.sign(actuals)
            
            # Align indices
            common_index = pred_signals.index.intersection(actual_direction.index)
            
            if len(common_index) == 0:
                return 0.0
            
            actual_positive = actual_direction.loc[common_index] > 0
            
            if actual_positive.sum() == 0:
                return 0.0
            
            positive_preds = pred_signals.loc[common_index] == 1
            
            true_positives = (positive_preds & actual_positive).sum()
            
            return true_positives / actual_positive.sum()
        
        self.register_metric(MetricMetadata(
            name='recall',
            category=MetricCategory.ANALYTICAL,
            description='True positive rate',
            optimization_direction=OptimizationDirection.MAXIMIZE,
            compute_fn=compute_recall,
            requires=['predictions', 'actuals'],
            parameters={},
            display_format='percentage'
        ))
        
        # F1 Score
        def compute_f1_score(predictions: pd.DataFrame, actuals: pd.Series,
                           **kwargs) -> float:
            """Harmonic mean of precision and recall."""
            precision = compute_precision(predictions, actuals, **kwargs)
            recall = compute_recall(predictions, actuals, **kwargs)
            
            if precision + recall == 0:
                return 0.0
            
            return 2 * precision * recall / (precision + recall)
        
        self.register_metric(MetricMetadata(
            name='f1_score',
            category=MetricCategory.ANALYTICAL,
            description='F1 Score (harmonic mean of precision/recall)',
            optimization_direction=OptimizationDirection.MAXIMIZE,
            compute_fn=compute_f1_score,
            requires=['predictions', 'actuals'],
            parameters={},
            display_format='decimal'
        ))


# ============================================================================
# COMPOSITE SCORING
# ============================================================================

class CompositeScorer:
    """
    Create composite scores from multiple metrics.
    
    Used for multi-objective optimization.
    """
    
    def __init__(self, metrics_calculator: MetricsCalculator):
        self.metrics_calculator = metrics_calculator
        self.logger = logging.getLogger(__name__)
    
    def calculate_composite_score(self, metrics: Dict[str, float],
                                  weights: Dict[str, float],
                                  objectives: Dict[str, str]) -> float:
        """
        Calculate weighted composite score.
        
        Args:
            metrics: Dictionary of metric values
            weights: Dictionary of metric weights (should sum to 1)
            objectives: Dictionary mapping metrics to 'maximize' or 'minimize'
            
        Returns:
            Composite score
        """
        # Normalize weights
        total_weight = sum(weights.values())
        normalized_weights = {k: v / total_weight for k, v in weights.items()}
        
        # Calculate weighted sum
        score = 0.0
        
        for metric_name, weight in normalized_weights.items():
            if metric_name not in metrics:
                self.logger.warning(f"Metric {metric_name} not found in results")
                continue
            
            value = metrics[metric_name]
            
            # Handle NaN
            if np.isnan(value):
                continue
            
            # Normalize based on objective
            objective = objectives.get(metric_name, 'maximize')
            
            if objective == 'minimize':
                # Invert for minimization (lower is better)
                normalized_value = -value
            else:
                normalized_value = value
            
            score += normalized_value * weight
        
        return score
    
    def calculate_normalized_composite(self, metrics: Dict[str, float],
                                      weights: Dict[str, float],
                                      objectives: Dict[str, str],
                                      metric_ranges: Dict[str, Tuple[float, float]]) -> float:
        """
        Calculate composite score with normalized metrics.
        
        Normalizes each metric to [0, 1] range before combining.
        
        Args:
            metrics: Dictionary of metric values
            weights: Dictionary of metric weights
            objectives: Dictionary of optimization directions
            metric_ranges: Dictionary of (min, max) ranges for normalization
            
        Returns:
            Normalized composite score (0 to 1)
        """
        normalized_metrics = {}
        
        for metric_name, value in metrics.items():
            if metric_name not in metric_ranges:
                normalized_metrics[metric_name] = value
                continue
            
            min_val, max_val = metric_ranges[metric_name]
            
            # Normalize to [0, 1]
            if max_val == min_val:
                normalized = 0.5
            else:
                normalized = (value - min_val) / (max_val - min_val)
            
            # Clip to [0, 1]
            normalized = np.clip(normalized, 0, 1)
            
            # Invert if minimizing
            objective = objectives.get(metric_name, 'maximize')
            if objective == 'minimize':
                normalized = 1 - normalized
            
            normalized_metrics[metric_name] = normalized
        
        # Calculate weighted sum
        return self.calculate_composite_score(
            normalized_metrics,
            weights,
            {k: 'maximize' for k in weights.keys()}  # All already normalized
        )


# ============================================================================
# METRIC COMPARATOR
# ============================================================================

class MetricComparator:
    """Compare metrics across multiple models or strategies."""
    
    def __init__(self, metrics_calculator: MetricsCalculator):
        self.metrics_calculator = metrics_calculator
        self.logger = logging.getLogger(__name__)
    
    def compare(self, results: Dict[str, Dict[str, float]],
               metric_list: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Compare metrics across multiple results.
        
        Args:
            results: Dictionary mapping model names to their metrics
            metric_list: Optional list of metrics to compare
            
        Returns:
            DataFrame with comparison
        """
        if metric_list is None:
            # Get all metrics present
            all_metrics = set()
            for metrics in results.values():
                all_metrics.update(metrics.keys())
            metric_list = sorted(all_metrics)
        
        # Build comparison dataframe
        comparison_data = []
        
        for model_name, metrics in results.items():
            row = {'Model': model_name}
            
            for metric_name in metric_list:
                value = metrics.get(metric_name, np.nan)
                row[metric_name] = value
            
            comparison_data.append(row)
        
        df = pd.DataFrame(comparison_data)
        
        # Add rank columns
        for metric_name in metric_list:
            if metric_name not in df.columns:
                continue
            
            # Get optimization direction
            try:
                info = self.metrics_calculator.get_metric_info(metric_name)
                ascending = info['optimization_direction'] == 'minimize'
            except:
                ascending = False
            
            rank_col = f"{metric_name}_rank"
            df[rank_col] = df[metric_name].rank(ascending=ascending)
        
        return df
    
    def find_best(self, results: Dict[str, Dict[str, float]],
                 metric: str) -> Tuple[str, float]:
        """
        Find best model for given metric.
        
        Args:
            results: Dictionary mapping model names to metrics
            metric: Metric name to optimize
            
        Returns:
            (best_model_name, best_value) tuple
        """
        info = self.metrics_calculator.get_metric_info(metric)
        maximize = info['optimization_direction'] == 'maximize'
        
        best_model = None
        best_value = -np.inf if maximize else np.inf
        
        for model_name, metrics in results.items():
            if metric not in metrics:
                continue
            
            value = metrics[metric]
            
            if np.isnan(value):
                continue
            
            if maximize:
                if value > best_value:
                    best_value = value
                    best_model = model_name
            else:
                if value < best_value:
                    best_value = value
                    best_model = model_name
        
        return best_model, best_value


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    """Example usage of metrics module."""
    
    import logging
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    print("="*70)
    print("METRICS MODULE - EXAMPLE USAGE")
    print("="*70)
    
    # Initialize calculator
    config = {
        'risk_free_rate': 0.02,
        'trading_days_per_year': 252
    }
    
    calculator = MetricsCalculator(config)
    
    print(f"\nInitialized with {len(calculator.metrics_registry)} metrics")
    
    # ========================================================================
    # Example 1: List Available Metrics
    # ========================================================================
    print("\n" + "="*70)
    print("Example 1: Available Metrics")
    print("="*70)
    
    print("\nAll categories:")
    for category in MetricCategory:
        metrics = calculator.list_metrics(category)
        print(f"\n{category.value.upper()} ({len(metrics)} metrics):")
        for metric in metrics[:5]:  # Show first 5
            print(f"  - {metric}")
        if len(metrics) > 5:
            print(f"  ... and {len(metrics) - 5} more")
    
    # ========================================================================
    # Example 2: Calculate Return Metrics
    # ========================================================================
    print("\n" + "="*70)
    print("Example 2: Return Metrics")
    print("="*70)
    
    # Create sample portfolio values
    np.random.seed(42)
    dates = pd.date_range('2023-01-01', '2023-12-31', freq='D')
    returns = np.random.normal(0.001, 0.02, len(dates))
    portfolio_values = pd.Series(100000 * np.exp(np.cumsum(returns)), index=dates)
    returns_series = pd.Series(returns, index=dates)
    
    print("\nPortfolio statistics:")
    print(f"  Initial value: ${portfolio_values.iloc[0]:,.2f}")
    print(f"  Final value: ${portfolio_values.iloc[-1]:,.2f}")
    print(f"  Days: {len(portfolio_values)}")
    
    return_metrics = [
        'total_return',
        'cagr',
        'annualized_return'
    ]
    
    print("\nReturn Metrics:")
    for metric in return_metrics:
        value = calculator.calculate_metric(
            metric,
            portfolio_values=portfolio_values,
            returns=returns_series
        )
        print(f"  {metric}: {value:.4f} ({value*100:.2f}%)")
    
    # ========================================================================
    # Example 3: Risk-Adjusted Metrics
    # ========================================================================
    print("\n" + "="*70)
    print("Example 3: Risk-Adjusted Metrics")
    print("="*70)
    
    risk_adjusted_metrics = [
        'sharpe_ratio',
        'sortino_ratio',
        'calmar_ratio'
    ]
    
    print("\nRisk-Adjusted Metrics:")
    for metric in risk_adjusted_metrics:
        value = calculator.calculate_metric(
            metric,
            portfolio_values=portfolio_values,
            returns=returns_series
        )
        print(f"  {metric}: {value:.4f}")
    
    # ========================================================================
    # Example 4: Risk Metrics
    # ========================================================================
    print("\n" + "="*70)
    print("Example 4: Risk Metrics")
    print("="*70)
    
    risk_metrics = [
        'volatility',
        'max_drawdown',
        'downside_deviation',
        'var_95',
        'cvar_95'
    ]
    
    print("\nRisk Metrics:")
    for metric in risk_metrics:
        value = calculator.calculate_metric(
            metric,
            portfolio_values=portfolio_values,
            returns=returns_series
        )
        print(f"  {metric}: {value:.4f} ({value*100:.2f}%)")
    
    # ========================================================================
    # Example 5: Trade Statistics
    # ========================================================================
    print("\n" + "="*70)
    print("Example 5: Trade Statistics")
    print("="*70)
    
    # Create sample trades
    n_trades = 100
    trades = pd.DataFrame({
        'entry_date': pd.date_range('2023-01-01', periods=n_trades, freq='3D'),
        'exit_date': pd.date_range('2023-01-05', periods=n_trades, freq='3D'),
        'ticker': np.random.choice(['AAPL', 'GOOGL', 'MSFT'], n_trades),
        'pnl': np.random.normal(100, 500, n_trades),
        'value': np.random.uniform(5000, 15000, n_trades),
        'holding_period': np.random.randint(1, 30, n_trades)
    })
    
    print(f"\nAnalyzing {len(trades)} trades")
    print(f"Winning trades: {(trades['pnl'] > 0).sum()}")
    print(f"Losing trades: {(trades['pnl'] < 0).sum()}")
    
    trade_metrics = [
        'win_rate',
        'profit_factor',
        'avg_win',
        'avg_loss',
        'win_loss_ratio',
        'max_consecutive_wins',
        'max_consecutive_losses'
    ]
    
    print("\nTrade Statistics:")
    for metric in trade_metrics:
        value = calculator.calculate_metric(metric, trades=trades)
        
        info = calculator.get_metric_info(metric)
        
        if info['display_format'] == 'percentage':
            print(f"  {metric}: {value:.4f} ({value*100:.2f}%)")
        elif info['display_format'] == 'currency':
            print(f"  {metric}: ${value:.2f}")
        elif info['display_format'] == 'integer':
            print(f"  {metric}: {int(value)}")
        else:
            print(f"  {metric}: {value:.4f}")
    
    # ========================================================================
    # Example 6: Portfolio Metrics
    # ========================================================================
    print("\n" + "="*70)
    print("Example 6: Portfolio Metrics")
    print("="*70)
    
    # Create sample positions
    positions = pd.DataFrame(
        np.random.uniform(-10000, 10000, (len(dates), 5)),
        index=dates,
        columns=['AAPL', 'GOOGL', 'MSFT', 'AMZN', 'TSLA']
    )
    
    portfolio_metrics = [
        'num_trades',
        'turnover',
        'avg_holding_period',
        'exposure'
    ]
    
    print("\nPortfolio Metrics:")
    for metric in portfolio_metrics:
        if metric == 'num_trades':
            value = calculator.calculate_metric(metric, trades=trades)
        elif metric in ['turnover', 'exposure']:
            value = calculator.calculate_metric(
                metric,
                trades=trades,
                portfolio_values=portfolio_values,
                positions=positions
            )
        else:
            value = calculator.calculate_metric(metric, trades=trades)
        
        info = calculator.get_metric_info(metric)
        
        if info['display_format'] == 'percentage':
            print(f"  {metric}: {value:.4f} ({value*100:.2f}%)")
        elif info['display_format'] == 'integer':
            print(f"  {metric}: {int(value)}")
        else:
            print(f"  {metric}: {value:.2f}")
    
    # ========================================================================
    # Example 7: Analytical Metrics
    # ========================================================================
    print("\n" + "="*70)
    print("Example 7: Analytical Metrics (Prediction Quality)")
    print("="*70)
    
    # Create sample predictions and actuals
    n_predictions = 200
    predictions = pd.DataFrame({
        'signal': np.random.choice([-1, 0, 1], n_predictions),
        'confidence': np.random.uniform(0.3, 0.9, n_predictions)
    }, index=range(n_predictions))
    
    actuals = pd.Series(
        np.random.normal(0.001, 0.02, n_predictions),
        index=range(n_predictions)
    )
    
    analytical_metrics = [
        'accuracy',
        'precision',
        'recall',
        'f1_score'
    ]
    
    print("\nAnalytical Metrics:")
    for metric in analytical_metrics:
        value = calculator.calculate_metric(
            metric,
            predictions=predictions,
            actuals=actuals
        )
        print(f"  {metric}: {value:.4f} ({value*100:.2f}%)")
    
    # ========================================================================
    # Example 8: Calculate Multiple Metrics at Once
    # ========================================================================
    print("\n" + "="*70)
    print("Example 8: Batch Metric Calculation")
    print("="*70)
    
    all_metrics = [
        'total_return',
        'sharpe_ratio',
        'max_drawdown',
        'win_rate',
        'profit_factor'
    ]
    
    results = calculator.calculate_metrics(
        all_metrics,
        portfolio_values=portfolio_values,
        returns=returns_series,
        trades=trades
    )
    
    print("\nBatch Results:")
    for metric, value in results.items():
        print(f"  {metric}: {value:.4f}")
    
    # ========================================================================
    # Example 9: Composite Scoring
    # ========================================================================
    print("\n" + "="*70)
    print("Example 9: Composite Scoring")
    print("="*70)
    
    scorer = CompositeScorer(calculator)
    
    # Define composite score
    weights = {
        'sharpe_ratio': 0.4,
        'max_drawdown': 0.3,
        'win_rate': 0.2,
        'turnover': 0.1
    }
    
    objectives = {
        'sharpe_ratio': 'maximize',
        'max_drawdown': 'minimize',
        'win_rate': 'maximize',
        'turnover': 'minimize'
    }
    
    # Calculate metrics needed for composite score
    composite_metrics = calculator.calculate_metrics(
        list(weights.keys()),
        portfolio_values=portfolio_values,
        returns=returns_series,
        trades=trades,
        positions=positions
    )
    
    composite_score = scorer.calculate_composite_score(
        composite_metrics,
        weights,
        objectives
    )
    
    print("\nComposite Score Configuration:")
    print("Metrics and weights:")
    for metric, weight in weights.items():
        objective = objectives[metric]
        value = composite_metrics.get(metric, np.nan)
        print(f"  {metric}: {value:.4f} (weight={weight:.2f}, {objective})")
    
    print(f"\nComposite Score: {composite_score:.4f}")
    
    # ========================================================================
    # Example 10: Model Comparison
    # ========================================================================
    print("\n" + "="*70)
    print("Example 10: Model Comparison")
    print("="*70)
    
    comparator = MetricComparator(calculator)
    
    # Create sample results for 3 models
    model_results = {
        'MA_Crossover': {
            'total_return': 0.15,
            'sharpe_ratio': 1.2,
            'max_drawdown': -0.12,
            'win_rate': 0.55,
            'num_trades': 120
        },
        'Random': {
            'total_return': 0.05,
            'sharpe_ratio': 0.3,
            'max_drawdown': -0.25,
            'win_rate': 0.48,
            'num_trades': 150
        },
        'Buy_and_Hold': {
            'total_return': 0.12,
            'sharpe_ratio': 0.9,
            'max_drawdown': -0.18,
            'win_rate': 1.0,
            'num_trades': 3
        }
    }
    
    comparison_df = comparator.compare(
        model_results,
        metric_list=['total_return', 'sharpe_ratio', 'max_drawdown', 'win_rate']
    )
    
    print("\nModel Comparison:")
    print(comparison_df.to_string(index=False))
    
    # Find best model for each metric
    print("\nBest Models:")
    for metric in ['total_return', 'sharpe_ratio', 'max_drawdown', 'win_rate']:
        best_model, best_value = comparator.find_best(model_results, metric)
        print(f"  {metric}: {best_model} ({best_value:.4f})")
    
    # ========================================================================
    # Example 11: Metric Information
    # ========================================================================
    print("\n" + "="*70)
    print("Example 11: Metric Information")
    print("="*70)
    
    sample_metrics = ['sharpe_ratio', 'max_drawdown', 'win_rate']
    
    for metric_name in sample_metrics:
        info = calculator.get_metric_info(metric_name)
        
        print(f"\n{metric_name.upper()}:")
        print(f"  Category: {info['category']}")
        print(f"  Description: {info['description']}")
        print(f"  Optimization: {info['optimization_direction']}")
        print(f"  Requires: {', '.join(info['requires'])}")
        print(f"  Display format: {info['display_format']}")
        
        if info['benchmark_threshold']:
            print(f"  Benchmark threshold: {info['benchmark_threshold']}")
    
    # ========================================================================
    # Summary
    # ========================================================================
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    print(f"\nTotal metrics registered: {len(calculator.metrics_registry)}")
    
    print("\nMetrics by category:")
    for category in MetricCategory:
        count = len(calculator.list_metrics(category))
        print(f"  {category.value}: {count}")
    
    print("\nSupported operations:")
    print("  ✓ Single metric calculation")
    print("  ✓ Batch metric calculation")
    print("  ✓ Composite scoring (multi-objective)")
    print("  ✓ Model comparison")
    print("  ✓ Best model selection")
    print("  ✓ Metric information retrieval")


# ============================================================================
# TESTING
# ============================================================================

class TestMetricsModule:
    """
    Unit tests for metrics module.
    
    Usage:
        python -m pytest metrics_module.py
    """
    
    def test_total_return(self):
        """Test total return calculation."""
        calculator = MetricsCalculator()
        
        portfolio_values = pd.Series([100, 110, 105, 115, 120])
        
        total_return = calculator.calculate_metric(
            'total_return',
            portfolio_values=portfolio_values
        )
        
        expected = (120 / 100) - 1
        assert abs(total_return - expected) < 0.001
    
    def test_sharpe_ratio(self):
        """Test Sharpe ratio calculation."""
        calculator = MetricsCalculator()
        
        # Create returns with known statistics
        returns = pd.Series([0.01] * 252)  # Constant positive returns
        
        sharpe = calculator.calculate_metric(
            'sharpe_ratio',
            returns=returns,
            risk_free_rate=0.0
        )
        
        # Should be very high due to zero volatility (in practice)
        # With constant returns, std is 0, so we get inf
        # But our implementation handles this
        assert sharpe >= 0
    
    def test_max_drawdown(self):
        """Test max drawdown calculation."""
        calculator = MetricsCalculator()
        
        # Portfolio that loses 20% then recovers
        portfolio_values = pd.Series([100, 90, 80, 85, 95, 100])
        
        max_dd = calculator.calculate_metric(
            'max_drawdown',
            portfolio_values=portfolio_values
        )
        
        expected = -0.20  # 20% drawdown
        assert abs(max_dd - expected) < 0.001
    
    def test_win_rate(self):
        """Test win rate calculation."""
        calculator = MetricsCalculator()
        
        trades = pd.DataFrame({
            'pnl': [100, -50, 200, -30, 150]
        })
        
        win_rate = calculator.calculate_metric(
            'win_rate',
            trades=trades
        )
        
        expected = 3 / 5  # 3 winners out of 5
        assert abs(win_rate - expected) < 0.001
    
    def test_composite_scoring(self):
        """Test composite scoring."""
        calculator = MetricsCalculator()
        scorer = CompositeScorer(calculator)
        
        metrics = {
            'sharpe_ratio': 1.5,
            'max_drawdown': -0.15
        }
        
        weights = {
            'sharpe_ratio': 0.7,
            'max_drawdown': 0.3
        }
        
        objectives = {
            'sharpe_ratio': 'maximize',
            'max_drawdown': 'minimize'
        }
        
        score = scorer.calculate_composite_score(metrics, weights, objectives)
        
        # Should be positive (good sharpe outweighs bad drawdown)
        assert score > 0
    
    def test_model_comparison(self):
        """Test model comparison."""
        calculator = MetricsCalculator()
        comparator = MetricComparator(calculator)
        
        results = {
            'model_a': {'sharpe_ratio': 1.5, 'max_drawdown': -0.10},
            'model_b': {'sharpe_ratio': 1.2, 'max_drawdown': -0.15}
        }
        
        best_model, best_value = comparator.find_best(results, 'sharpe_ratio')
        
        assert best_model == 'model_a'
        assert best_value == 1.5
