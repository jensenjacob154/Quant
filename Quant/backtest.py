"""
Backtest Module - Complete Implementation
==========================================

Comprehensive backtesting system with realistic trading simulation,
portfolio management, transaction costs, and performance analysis.
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Optional, Tuple, Callable, Any
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
import pickle
import json


# ============================================================================
# ENUMS AND DATA CLASSES
# ============================================================================

class PositionSizingMethod(Enum):
    """Position sizing methods"""
    EQUAL_WEIGHT = "equal_weight"
    CONFIDENCE_WEIGHTED = "confidence_weighted"
    RISK_PARITY = "risk_parity"
    KELLY = "kelly"
    CUSTOM = "custom"


class RebalanceFrequency(Enum):
    """Rebalancing frequencies"""
    DAILY = "daily"
    WEEKLY = "weekly"
    MONTHLY = "monthly"
    ON_SIGNAL = "on_signal"


@dataclass
class Trade:
    """Represents a single trade"""
    entry_date: datetime
    exit_date: Optional[datetime]
    ticker: str
    direction: int  # 1 for long, -1 for short
    entry_price: float
    exit_price: Optional[float]
    shares: float
    entry_value: float
    exit_value: Optional[float]
    pnl: Optional[float]
    pnl_pct: Optional[float]
    commission: float
    slippage: float
    holding_period: Optional[int]  # days
    signal_confidence: float
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    exit_reason: str = "open"  # open, signal, stop_loss, take_profit, timeout
    
    def close(self, exit_date: datetime, exit_price: float,
              commission: float, exit_reason: str = "signal"):
        """Close the trade"""
        self.exit_date = exit_date
        self.exit_price = exit_price
        self.exit_value = self.shares * exit_price * self.direction
        self.exit_reason = exit_reason
        
        # Calculate P&L
        self.pnl = self.exit_value - self.entry_value - commission - self.commission
        self.pnl_pct = self.pnl / abs(self.entry_value)
        
        # Calculate holding period
        self.holding_period = (exit_date - self.entry_date).days
    
    def is_open(self) -> bool:
        """Check if trade is still open"""
        return self.exit_date is None


@dataclass
class Portfolio:
    """Portfolio state"""
    cash: float
    positions: Dict[str, float] = field(default_factory=dict)  # ticker -> shares
    open_trades: Dict[str, Trade] = field(default_factory=dict)  # ticker -> Trade
    equity: float = 0.0
    leverage: float = 0.0
    long_exposure: float = 0.0
    short_exposure: float = 0.0
    
    def update_equity(self, prices: pd.Series):
        """Update portfolio equity based on current prices"""
        position_value = 0.0
        long_value = 0.0
        short_value = 0.0
        
        for ticker, shares in self.positions.items():
            if ticker in prices:
                value = shares * prices[ticker]
                position_value += value
                
                if shares > 0:
                    long_value += value
                else:
                    short_value += abs(value)
        
        self.equity = self.cash + position_value
        self.long_exposure = long_value / self.equity if self.equity > 0 else 0
        self.short_exposure = short_value / self.equity if self.equity > 0 else 0
        self.leverage = (long_value + short_value) / self.equity if self.equity > 0 else 0
    
    def get_position(self, ticker: str) -> float:
        """Get position size for ticker"""
        return self.positions.get(ticker, 0.0)
    
    def has_position(self, ticker: str) -> bool:
        """Check if has position in ticker"""
        return ticker in self.positions and abs(self.positions[ticker]) > 0


# ============================================================================
# PORTFOLIO MANAGER
# ============================================================================

class PositionSizer:
    """Handles position sizing logic"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.method = config.get('method', 'equal_weight')
        self.max_position_size = config.get('max_position_size', 0.1)
        self.min_position_size = config.get('min_position_size', 0.01)
        self.max_positions = config.get('max_positions', 20)
        
        # Method-specific parameters
        self.confidence_scaling = config.get('confidence_scaling', 'linear')
        self.risk_lookback = config.get('risk_lookback', 20)
        self.target_risk = config.get('target_risk', 0.15)
        
        self.logger = logging.getLogger(__name__)
    
    def calculate_position_sizes(self, signals: pd.DataFrame,
                                 portfolio: Portfolio,
                                 prices: pd.Series,
                                 volatilities: Optional[pd.Series] = None) -> Dict[str, float]:
        """
        Calculate position sizes for signals
        
        Args:
            signals: DataFrame with 'signal' and 'confidence' columns
            portfolio: Current portfolio state
            prices: Current prices
            volatilities: Optional volatilities for risk parity
            
        Returns:
            Dict mapping ticker to target position value
        """
        if self.method == 'equal_weight':
            return self._equal_weight(signals, portfolio, prices)
        elif self.method == 'confidence_weighted':
            return self._confidence_weighted(signals, portfolio, prices)
        elif self.method == 'risk_parity':
            return self._risk_parity(signals, portfolio, prices, volatilities)
        elif self.method == 'kelly':
            return self._kelly_criterion(signals, portfolio, prices)
        else:
            raise ValueError(f"Unknown position sizing method: {self.method}")
    
    def _equal_weight(self, signals: pd.DataFrame, portfolio: Portfolio,
                     prices: pd.Series) -> Dict[str, float]:
        """Equal weight position sizing"""
        # Get buy signals
        buy_signals = signals[signals['signal'] == 1]
        
        # Count existing positions + new signals
        total_positions = len(portfolio.positions) + len(buy_signals)
        total_positions = min(total_positions, self.max_positions)
        
        if total_positions == 0:
            return {}
        
        # Calculate position size
        position_size = portfolio.equity / total_positions
        position_size = np.clip(
            position_size / portfolio.equity,
            self.min_position_size,
            self.max_position_size
        )
        
        # Assign position sizes
        target_positions = {}
        for ticker in buy_signals.index:
            if ticker in prices:
                target_positions[ticker] = position_size * portfolio.equity
        
        return target_positions
    
    def _confidence_weighted(self, signals: pd.DataFrame, portfolio: Portfolio,
                            prices: pd.Series) -> Dict[str, float]:
        """Confidence-weighted position sizing"""
        buy_signals = signals[signals['signal'] == 1].copy()
        
        if len(buy_signals) == 0:
            return {}
        
        # Scale confidences
        confidences = buy_signals['confidence']
        
        if self.confidence_scaling == 'linear':
            weights = confidences
        elif self.confidence_scaling == 'exponential':
            weights = np.exp(confidences) - 1
        elif self.confidence_scaling == 'logarithmic':
            weights = np.log1p(confidences)
        else:
            weights = confidences
        
        # Normalize weights
        weights = weights / weights.sum()
        
        # Calculate position sizes
        target_positions = {}
        for ticker, weight in weights.items():
            position_size = weight * portfolio.equity
            position_size = np.clip(
                position_size / portfolio.equity,
                self.min_position_size,
                self.max_position_size
            )
            
            if ticker in prices:
                target_positions[ticker] = position_size * portfolio.equity
        
        return target_positions
    
    def _risk_parity(self, signals: pd.DataFrame, portfolio: Portfolio,
                    prices: pd.Series, volatilities: Optional[pd.Series]) -> Dict[str, float]:
        """Risk parity position sizing"""
        buy_signals = signals[signals['signal'] == 1]
        
        if len(buy_signals) == 0 or volatilities is None:
            return self._equal_weight(signals, portfolio, prices)
        
        # Get volatilities for buy signals
        signal_vols = volatilities.loc[buy_signals.index]
        
        # Inverse volatility weighting
        inv_vols = 1.0 / signal_vols.clip(lower=0.01)
        weights = inv_vols / inv_vols.sum()
        
        # Scale to target risk
        target_positions = {}
        for ticker, weight in weights.items():
            position_size = weight * portfolio.equity
            position_size = np.clip(
                position_size / portfolio.equity,
                self.min_position_size,
                self.max_position_size
            )
            
            if ticker in prices:
                target_positions[ticker] = position_size * portfolio.equity
        
        return target_positions
    
    def _kelly_criterion(self, signals: pd.DataFrame, portfolio: Portfolio,
                        prices: pd.Series) -> Dict[str, float]:
        """Kelly criterion position sizing"""
        # Simplified Kelly: f* = (p*b - q) / b
        # where p = win probability, q = 1-p, b = win/loss ratio
        # Use confidence as p estimate
        
        buy_signals = signals[signals['signal'] == 1].copy()
        
        if len(buy_signals) == 0:
            return {}
        
        # Assume average win/loss ratio of 1.5 (can be learned from history)
        b = 1.5
        
        target_positions = {}
        for ticker, row in buy_signals.iterrows():
            p = row['confidence']
            q = 1 - p
            
            # Kelly fraction
            f_kelly = (p * b - q) / b
            
            # Use fractional Kelly (e.g., 0.5x) for safety
            f_kelly = f_kelly * 0.5
            
            # Clip to limits
            f_kelly = np.clip(f_kelly, self.min_position_size, self.max_position_size)
            
            if ticker in prices and f_kelly > 0:
                target_positions[ticker] = f_kelly * portfolio.equity
        
        return target_positions


# ============================================================================
# TRANSACTION COST CALCULATOR
# ============================================================================

class TransactionCostCalculator:
    """Calculate trading costs"""
    
    def __init__(self, config: Dict):
        self.config = config
        
        # Commission
        commission_cfg = config.get('commission', {})
        self.commission_type = commission_cfg.get('type', 'percentage')
        self.commission_rate = commission_cfg.get('rate', 0.001)
        self.commission_min = commission_cfg.get('minimum', 1.0)
        
        # Slippage
        slippage_cfg = config.get('slippage', {})
        self.slippage_model = slippage_cfg.get('model', 'fixed')
        self.slippage_rate = slippage_cfg.get('rate', 0.0005)
        
        self.logger = logging.getLogger(__name__)
    
    def calculate_commission(self, trade_value: float) -> float:
        """Calculate commission for trade"""
        if self.commission_type == 'percentage':
            commission = abs(trade_value) * self.commission_rate
            return max(commission, self.commission_min)
        elif self.commission_type == 'fixed':
            return self.commission_rate
        else:
            return 0.0
    
    def calculate_slippage(self, price: float, shares: float,
                          direction: int, volatility: Optional[float] = None) -> float:
        """Calculate slippage cost"""
        if self.slippage_model == 'fixed':
            slippage_price = price * self.slippage_rate * direction
            return abs(shares * slippage_price)
        elif self.slippage_model == 'volatility_based' and volatility is not None:
            slippage_rate = self.slippage_rate * (1 + volatility * 10)
            slippage_price = price * slippage_rate * direction
            return abs(shares * slippage_price)
        else:
            return 0.0
    
    def apply_slippage_to_price(self, price: float, direction: int,
                               volatility: Optional[float] = None) -> float:
        """Apply slippage to execution price"""
        if self.slippage_model == 'fixed':
            return price * (1 + self.slippage_rate * direction)
        elif self.slippage_model == 'volatility_based' and volatility is not None:
            slippage_rate = self.slippage_rate * (1 + volatility * 10)
            return price * (1 + slippage_rate * direction)
        else:
            return price


# ============================================================================
# BACKTESTER
# ============================================================================

class Backtester:
    """
    Main backtesting engine
    
    Simulates trading strategies with realistic constraints and costs.
    """
    
    def __init__(self, config: Dict):
        """
        Initialize backtester
        
        Args:
            config: Backtest configuration dictionary
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Portfolio settings
        self.initial_capital = config['portfolio']['initial_capital']
        self.long_only = config['portfolio']['constraints'].get('long_only', True)
        self.max_leverage = config['portfolio']['constraints'].get('max_leverage', 1.0)
        self.max_positions = config['portfolio']['position_sizing'].get('max_positions', 20)
        
        # Components
        self.position_sizer = PositionSizer(config['portfolio']['position_sizing'])
        self.cost_calculator = TransactionCostCalculator(config['trading_costs'])
        
        # Risk management
        self.risk_config = config.get('risk_management', {})
        self.stop_loss_pct = self.risk_config.get('stop_loss', {}).get('value', 0.1)
        self.take_profit_pct = self.risk_config.get('take_profit', {}).get('value', 0.2)
        self.position_timeout = self.risk_config.get('position_timeout', {}).get('max_holding_days')
        
        # Rebalancing
        rebalance_config = config['portfolio'].get('rebalancing', {})
        self.rebalance_frequency = rebalance_config.get('frequency', 'daily')
        self.rebalance_threshold = rebalance_config.get('threshold', 0.05)
        
        # State
        self.portfolio: Optional[Portfolio] = None
        self.trades: List[Trade] = []
        self.portfolio_history: List[Dict] = []
        self.positions_history: List[pd.Series] = []
        
        self.logger.info(f"Backtester initialized with ${self.initial_capital:,.0f} capital")
    
    def run(self, model, data: pd.DataFrame, start_date: datetime,
            end_date: datetime) -> 'BacktestResult':
        """
        Run backtest on a single model
        
        Args:
            model: Model instance with predict() method
            data: Market data (MultiIndex: date, ticker)
            start_date: Backtest start date
            end_date: Backtest end date
            
        Returns:
            BacktestResult object
        """
        self.logger.info(
            f"Starting backtest from {start_date.date()} to {end_date.date()}"
        )
        
        # Initialize portfolio
        self.portfolio = Portfolio(cash=self.initial_capital)
        self.trades = []
        self.portfolio_history = []
        self.positions_history = []
        
        # Get trading dates
        dates = data.index.get_level_values(0).unique()
        dates = dates[(dates >= start_date) & (dates <= end_date)]
        dates = sorted(dates)
        
        # Run through each date
        for i, date in enumerate(dates):
            self.logger.debug(f"Processing date {i+1}/{len(dates)}: {date.date()}")
            
            try:
                # Get predictions from model
                predictions = model.predict(data, date, allow_retrain=True)
                
                # Get current prices
                prices = data.loc[date, 'close']
                
                # Execute trading logic
                self._process_date(date, predictions, prices, data)
                
            except Exception as e:
                self.logger.error(f"Error on {date.date()}: {e}")
                continue
        
        # Close all open positions at end
        self._close_all_positions(dates[-1], data.loc[dates[-1], 'close'])
        
        # Create result object
        result = BacktestResult(
            trades=pd.DataFrame([vars(t) for t in self.trades]),
            portfolio_history=pd.DataFrame(self.portfolio_history),
            positions_history=pd.DataFrame(self.positions_history),
            config=self.config,
            start_date=start_date,
            end_date=end_date
        )
        
        self.logger.info(f"Backtest complete. Final equity: ${self.portfolio.equity:,.2f}")
        
        return result
    
    def run_engine(self, engine, data: pd.DataFrame, start_date: datetime,
                   end_date: datetime, model_name: Optional[str] = None) -> 'BacktestResult':
        """
        Run backtest on a model engine
        
        Args:
            engine: ModelEngine instance
            data: Market data
            start_date: Backtest start
            end_date: Backtest end
            model_name: Specific model to backtest (if None, uses meta model)
            
        Returns:
            BacktestResult object
        """
        # Create wrapper that uses engine predictions
        class EngineWrapper:
            def __init__(self, engine, model_name):
                self.engine = engine
                self.model_name = model_name
            
            def predict(self, data, date, allow_retrain=True):
                all_preds = self.engine.predict(data, date, allow_retrain)
                
                if self.model_name:
                    return all_preds.get(self.model_name, pd.DataFrame())
                else:
                    # Use last model (typically meta model)
                    last_model = self.engine.execution_order[-1]
                    return all_preds.get(last_model, pd.DataFrame())
        
        wrapper = EngineWrapper(engine, model_name)
        return self.run(wrapper, data, start_date, end_date)
    
    def _process_date(self, date: datetime, predictions: pd.DataFrame,
                     prices: pd.Series, data: pd.DataFrame):
        """Process single trading day"""
        
        # Update portfolio equity
        self.portfolio.update_equity(prices)
        
        # Check stop losses and take profits
        self._check_exit_conditions(date, prices)
        
        # Generate target positions from signals
        target_positions = self._generate_target_positions(predictions, prices, data)
        
        # Execute trades to reach target positions
        self._execute_rebalance(date, target_positions, prices)
        
        # Record portfolio state
        self._record_portfolio_state(date, prices)
    
    def _generate_target_positions(self, predictions: pd.DataFrame,
                                   prices: pd.Series,
                                   data: pd.DataFrame) -> Dict[str, float]:
        """Generate target positions from predictions"""
        
        if predictions.empty:
            return {}
        
        # Calculate volatilities if needed
        volatilities = None
        if self.position_sizer.method == 'risk_parity':
            # Calculate rolling volatility
            lookback = self.position_sizer.risk_lookback
            volatilities = data.groupby(level='ticker')['close'].apply(
                lambda x: x.pct_change().rolling(lookback).std().iloc[-1]
            )
        
        # Get target position sizes
        target_positions = self.position_sizer.calculate_position_sizes(
            predictions, self.portfolio, prices, volatilities
        )
        
        # Handle sell signals (close positions)
        sell_signals = predictions[predictions['signal'] == -1]
        for ticker in sell_signals.index:
            if self.portfolio.has_position(ticker):
                target_positions[ticker] = 0.0
        
        return target_positions
    
    def _execute_rebalance(self, date: datetime, target_positions: Dict[str, float],
                          prices: pd.Series):
        """Execute trades to reach target positions"""
        
        # Close positions not in target
        for ticker in list(self.portfolio.positions.keys()):
            if ticker not in target_positions and self.portfolio.positions[ticker] != 0:
                self._close_position(date, ticker, prices[ticker], "signal")
        
        # Open/adjust positions
        for ticker, target_value in target_positions.items():
            if ticker not in prices:
                continue
            
            current_shares = self.portfolio.get_position(ticker)
            current_value = current_shares * prices[ticker]
            
            # Calculate required trade
            if abs(target_value - current_value) / self.portfolio.equity > self.rebalance_threshold:
                if current_shares == 0:
                    # Open new position
                    self._open_position(date, ticker, target_value, prices[ticker])
                else:
                    # Adjust existing position
                    self._adjust_position(date, ticker, target_value, prices[ticker])
    
    def _open_position(self, date: datetime, ticker: str, target_value: float,
                      price: float):
        """Open a new position"""
        
        # Calculate shares
        direction = 1 if target_value > 0 else -1
        
        # Apply slippage to price
        execution_price = self.cost_calculator.apply_slippage_to_price(price, direction)
        
        # Calculate shares
        shares = target_value / execution_price
        entry_value = shares * execution_price
        
        # Calculate costs
        commission = self.cost_calculator.calculate_commission(entry_value)
        slippage = self.cost_calculator.calculate_slippage(price, shares, direction)
        
        total_cost = abs(entry_value) + commission + slippage
        
        # Check if we have enough cash
        if total_cost > self.portfolio.cash:
            self.logger.warning(f"Insufficient cash for {ticker}: need ${total_cost:.2f}, have ${self.portfolio.cash:.2f}")
            return
        
        # Update portfolio
        self.portfolio.cash -= total_cost
        self.portfolio.positions[ticker] = shares
        
        # Create trade
        trade = Trade(
            entry_date=date,
            exit_date=None,
            ticker=ticker,
            direction=direction,
            entry_price=execution_price,
            exit_price=None,
            shares=shares,
            entry_value=entry_value,
            exit_value=None,
            pnl=None,
            pnl_pct=None,
            commission=commission,
            slippage=slippage,
            holding_period=None,
            signal_confidence=1.0,
            stop_loss=execution_price * (1 - self.stop_loss_pct * direction),
            take_profit=execution_price * (1 + self.take_profit_pct * direction)
        )
        
        self.portfolio.open_trades[ticker] = trade
        self.trades.append(trade)
        
        self.logger.debug(f"Opened {ticker}: {shares:.2f} shares @ ${execution_price:.2f}")
    
    def _close_position(self, date: datetime, ticker: str, price: float, reason: str):
        """Close an existing position"""
        
        if ticker not in self.portfolio.positions:
            return
        
        shares = self.portfolio.positions[ticker]
        if shares == 0:
            return
        
        direction = 1 if shares > 0 else -1
        
        # Apply slippage
        execution_price = self.cost_calculator.apply_slippage_to_price(price, -direction)
        
        # Calculate proceeds
        exit_value = shares * execution_price
        
        # Calculate costs
        commission = self.cost_calculator.calculate_commission(exit_value)
        
        # Update portfolio
        self.portfolio.cash += exit_value - commission
        self.portfolio.positions[ticker] = 0.0
        
        # Close trade
        if ticker in self.portfolio.open_trades:
            trade = self.portfolio.open_trades[ticker]
            trade.close(date, execution_price, commission, reason)
            del self.portfolio.open_trades[ticker]
            
            self.logger.debug(
                f"Closed {ticker}: P&L ${trade.pnl:.2f} ({trade.pnl_pct*100:.2f}%), "
                f"holding {trade.holding_period} days"
            )
    
    def _adjust_position(self, date: datetime, ticker: str, target_value: float,
                        price: float):
        """Adjust existing position (simplified: close and reopen)"""
        self._close_position(date, ticker, price, "rebalance")
        self._open_position(date, ticker, target_value, price)
    
    def _check_exit_conditions(self, date: datetime, prices: pd.Series):
        """Check stop loss, take profit, and timeout conditions"""
        
        for ticker, trade in list(self.portfolio.open_trades.items()):
            if ticker not in prices:
                continue
            
            price = prices[ticker]
            
            # Check stop loss
            if trade.stop_loss is not None:
                if trade.direction == 1 and price <= trade.stop_loss:
                    self._close_position(date, ticker, price, "stop_loss")
                    continue
                elif trade.direction == -1 and price >= trade.stop_loss:
                    self._close_position(date, ticker, price, "stop_loss")
                    continue
            
            # Check take profit
            if trade.take_profit is not None:
                if trade.direction == 1 and price >= trade.take_profit:
                    self._close_position(date, ticker, price, "take_profit")
                    continue
                elif trade.direction == -1 and price <= trade.take_profit:
                    self._close_position(date, ticker, price, "take_profit")
                    continue
            
            # Check timeout
            if self.position_timeout is not None:
                holding_days = (date - trade.entry_date).days
                if holding_days >= self.position_timeout:
                    self._close_position(date, ticker, price, "timeout")
                    continue
    
    def _close_all_positions(self, date: datetime, prices: pd.Series):
        """Close all open positions at end of backtest"""
        for ticker in list(self.portfolio.positions.keys()):
            if self.portfolio.positions[ticker] != 0 and ticker in prices:
                self._close_position(date, ticker, prices[ticker], "end_of_test")
    
    def _record_portfolio_state(self, date: datetime, prices: pd.Series):
        """Record current portfolio state"""
        
        # Portfolio snapshot
        self.portfolio_history.append({
            'date': date,
            'equity': self.portfolio.equity,
            'cash': self.portfolio.cash,
            'leverage': self.portfolio.leverage,
            'long_exposure': self.portfolio.long_exposure,
            'short_exposure': self.portfolio.short_exposure,
            'num_positions': len([p for p in self.portfolio.positions.values() if p != 0])
        })
        
        # Positions snapshot
        position_values = {}
        for ticker, shares in self.portfolio.positions.items():
            if ticker in prices and shares != 0:
                position_values[ticker] = shares * prices[ticker]
        
        self.positions_history.append(pd.Series(position_values, name=date))


# ============================================================================
# BACKTEST RESULT
# ============================================================================

class BacktestResult:
    """
    Backtest results with analysis and visualization
    """
    
    def __init__(self, trades: pd.DataFrame, portfolio_history: pd.DataFrame,
                 positions_history: pd.DataFrame, config: Dict,
                 start_date: datetime, end_date: datetime):
        """
        Initialize backtest result
        
        Args:
            trades: DataFrame of all trades
            portfolio_history: DataFrame of portfolio snapshots
            positions_history: DataFrame of position values over time
            config: Backtest configuration
            start_date: Backtest start date
            end_date: Backtest end date
        """
        self.trades = trades
        self.portfolio_history = portfolio_history.set_index('date')
        self.positions_history = positions_history
        self.config = config
        self.start_date = start_date
        self.end_date = end_date
        
        self.logger = logging.getLogger(__name__)
        
        # Cache for computed metrics
        self._metrics_cache: Dict[str, float] = {}
    
    def get_metrics(self, metric_list: Optional[List[str]] = None) -> Dict[str, float]:
        """
        Calculate performance metrics
        
        Args:
            metric_list: List of metric names (if None, calculate all)
            
        Returns:
            Dictionary of metric values
        """
        from Quant.metrics import MetricsCalculator
        
        calculator = MetricsCalculator({
            'risk_free_rate': 0.02,
            'trading_days_per_year': 252
        })
        
        # Prepare data for metrics
        portfolio_values = self.portfolio_history['equity']
        returns = portfolio_values.pct_change().fillna(0)
        
        # Default metrics if not specified
        if metric_list is None:
            metric_list = [
                'total_return', 'cagr', 'sharpe_ratio', 'sortino_ratio',
                'max_drawdown', 'calmar_ratio', 'volatility',
                'win_rate', 'profit_factor', 'num_trades'
            ]
        
        results = {}
        
        for metric in metric_list:
            # Check cache
            if metric in self._metrics_cache:
                results[metric] = self._metrics_cache[metric]
                continue
            
            try:
                if metric in ['win_rate', 'profit_factor', 'avg_win', 'avg_loss',
                             'win_loss_ratio', 'max_consecutive_wins',
                             'max_consecutive_losses', 'num_trades']:
                    value = calculator.calculate_metric(metric, trades=self.trades)
                elif metric in ['turnover', 'exposure', 'avg_holding_period']:
                    value = calculator.calculate_metric(
                        metric,
                        trades=self.trades,
                        portfolio_values=portfolio_values,
                        positions=self.positions_history
                    )
                else:
                    value = calculator.calculate_metric(
                        metric,
                        portfolio_values=portfolio_values,
                        returns=returns
                    )
                
                results[metric] = value
                self._metrics_cache[metric] = value
                
            except Exception as e:
                self.logger.warning(f"Failed to calculate {metric}: {e}")
                results[metric] = np.nan
        
        return results
    
    def get_trades(self) -> pd.DataFrame:
        """Get trades DataFrame"""
        return self.trades.copy()
    
    def get_portfolio_history(self) -> pd.DataFrame:
        """Get portfolio history"""
        return self.portfolio_history.copy()
    
    def get_positions_history(self) -> pd.DataFrame:
        """Get positions history"""
        return self.positions_history.copy()
    
    def get_returns(self) -> pd.Series:
        """Get returns series"""
        return self.portfolio_history['equity'].pct_change().fillna(0)
    
    def get_equity_curve(self) -> pd.Series:
        """Get equity curve"""
        return self.portfolio_history['equity']
    
    def get_drawdown_series(self) -> pd.Series:
        """Calculate drawdown series"""
        equity = self.portfolio_history['equity']
        running_max = equity.expanding().max()
        drawdown = (equity - running_max) / running_max
        return drawdown
    
    def compare_with_benchmark(self, benchmark_returns: pd.Series) -> Dict[str, float]:
        """
        Compare with benchmark
        
        Args:
            benchmark_returns: Benchmark return series
            
        Returns:
            Comparison metrics
        """
        returns = self.get_returns()
        
        # Align dates
        common_dates = returns.index.intersection(benchmark_returns.index)
        returns_aligned = returns.loc[common_dates]
        benchmark_aligned = benchmark_returns.loc[common_dates]
        
        # Calculate metrics
        from metrics import MetricsCalculator
        calculator = MetricsCalculator()
        
        metrics = {}
        
        # Strategy metrics
        metrics['strategy_return'] = calculator.calculate_metric(
            'total_return',
            portfolio_values=self.portfolio_history['equity']
        )
        metrics['strategy_sharpe'] = calculator.calculate_metric(
            'sharpe_ratio',
            returns=returns
        )
        metrics['strategy_volatility'] = calculator.calculate_metric(
            'volatility',
            returns=returns
        )
        
        # Benchmark metrics
        benchmark_equity = (1 + benchmark_aligned).cumprod() * self.config['portfolio']['initial_capital']
        metrics['benchmark_return'] = (benchmark_equity.iloc[-1] / benchmark_equity.iloc[0]) - 1
        metrics['benchmark_sharpe'] = calculator.calculate_metric(
            'sharpe_ratio',
            returns=benchmark_aligned
        )
        metrics['benchmark_volatility'] = calculator.calculate_metric(
            'volatility',
            returns=benchmark_aligned
        )
        
        # Comparison
        metrics['excess_return'] = metrics['strategy_return'] - metrics['benchmark_return']
        metrics['information_ratio'] = calculator.calculate_metric(
            'information_ratio',
            returns=returns_aligned,
            benchmark_returns=benchmark_aligned
        )
        
        # Beta
        covariance = returns_aligned.cov(benchmark_aligned)
        benchmark_variance = benchmark_aligned.var()
        metrics['beta'] = covariance / benchmark_variance if benchmark_variance > 0 else 0
        
        # Alpha (annualized)
        risk_free_rate = 0.02 / 252  # Daily
        metrics['alpha'] = (returns_aligned.mean() - risk_free_rate -
                           metrics['beta'] * (benchmark_aligned.mean() - risk_free_rate)) * 252
        
        return metrics
    
    def plot_equity_curve(self, output_path: str, benchmark_values: Optional[pd.Series] = None,
                         show_drawdown: bool = True):
        """
        Plot equity curve with optional benchmark
        
        Args:
            output_path: Path to save plot
            benchmark_values: Optional benchmark equity curve
            show_drawdown: Whether to show drawdown subplot
        """
        from visualizer import PortfolioVisualizer
        
        viz = PortfolioVisualizer()
        fig = viz.plot_equity_curve(
            self.portfolio_history['equity'],
            benchmark_values,
            title="Backtest Equity Curve",
            show_drawdown=show_drawdown
        )
        
        viz.save_plot(fig, output_path)
        self.logger.info(f"Saved equity curve to {output_path}")
    
    def plot_returns_distribution(self, output_path: str, bins: int = 50):
        """Plot returns distribution"""
        from visualizer import PortfolioVisualizer
        
        viz = PortfolioVisualizer()
        returns = self.get_returns()
        
        fig = viz.plot_returns_distribution(
            returns,
            title="Returns Distribution",
            bins=bins,
            show_normal=True
        )
        
        viz.save_plot(fig, output_path)
        self.logger.info(f"Saved returns distribution to {output_path}")
    
    def plot_trade_analysis(self, output_path: str):
        """Plot trade analysis"""
        from visualizer import TradeVisualizer
        
        viz = TradeVisualizer()
        fig = viz.plot_trade_analysis(
            self.trades,
            title="Trade Analysis"
        )
        
        viz.save_plot(fig, output_path)
        self.logger.info(f"Saved trade analysis to {output_path}")
    
    def plot_position_heatmap(self, output_path: str, top_n: int = 20):
        """Plot position heatmap"""
        from visualizer import TradeVisualizer
        
        viz = TradeVisualizer()
        
        # Convert positions list to DataFrame
        positions_df = pd.DataFrame(self.positions_history).T
        
        fig = viz.plot_position_heatmap(
            positions_df,
            top_n=top_n,
            title="Position Heatmap"
        )
        
        viz.save_plot(fig, output_path)
        self.logger.info(f"Saved position heatmap to {output_path}")
    
    def to_html(self, output_path: str):
        """
        Generate HTML report
        
        Args:
            output_path: Path to save HTML report
        """
        from visualizer import DashboardGenerator
        
        dashboard = DashboardGenerator()
        dashboard_path = dashboard.generate_backtest_dashboard(
            portfolio_values=self.portfolio_history['equity'],
            returns=self.get_returns(),
            trades=self.trades,
            metrics=self.get_metrics(),
            positions=pd.DataFrame(self.positions_history).T,
            output_filename=Path(output_path).name
        )
        
        self.logger.info(f"Generated HTML report at {dashboard_path}")
        return dashboard_path
    
    def to_json(self, output_path: str):
        """
        Export results to JSON
        
        Args:
            output_path: Path to save JSON
        """
        output = {
            'config': self.config,
            'start_date': self.start_date.isoformat(),
            'end_date': self.end_date.isoformat(),
            'metrics': self.get_metrics(),
            'summary': {
                'total_trades': len(self.trades),
                'final_equity': float(self.portfolio_history['equity'].iloc[-1]),
                'initial_capital': float(self.config['portfolio']['initial_capital'])
            }
        }
        
        with open(output_path, 'w') as f:
            json.dump(output, f, indent=2, default=str)
        
        self.logger.info(f"Exported results to {output_path}")
    
    def save(self, output_path: str):
        """
        Save complete result object
        
        Args:
            output_path: Path to save pickle file
        """
        with open(output_path, 'wb') as f:
            pickle.dump(self, f)
        
        self.logger.info(f"Saved result object to {output_path}")
    
    @staticmethod
    def load(input_path: str) -> 'BacktestResult':
        """
        Load result object
        
        Args:
            input_path: Path to pickle file
            
        Returns:
            BacktestResult object
        """
        with open(input_path, 'rb') as f:
            return pickle.load(f)


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def create_backtest_config(initial_capital: float = 100000,
                          commission_rate: float = 0.001,
                          slippage_rate: float = 0.0005,
                          position_sizing: str = "equal_weight",
                          max_positions: int = 20,
                          long_only: bool = True) -> Dict:
    """
    Create a basic backtest configuration
    
    Args:
        initial_capital: Starting capital
        commission_rate: Commission as percentage
        slippage_rate: Slippage as percentage
        position_sizing: Position sizing method
        max_positions: Maximum concurrent positions
        long_only: Whether to allow short selling
        
    Returns:
        Configuration dictionary
    """
    return {
        'portfolio': {
            'initial_capital': initial_capital,
            'position_sizing': {
                'method': position_sizing,
                'max_position_size': 0.1,
                'min_position_size': 0.01,
                'max_positions': max_positions
            },
            'constraints': {
                'long_only': long_only,
                'max_leverage': 1.0
            },
            'rebalancing': {
                'frequency': 'daily',
                'threshold': 0.05
            }
        },
        'trading_costs': {
            'commission': {
                'type': 'percentage',
                'rate': commission_rate,
                'minimum': 1.0
            },
            'slippage': {
                'model': 'fixed',
                'rate': slippage_rate
            }
        },
        'risk_management': {
            'stop_loss': {
                'enabled': True,
                'value': 0.1
            },
            'take_profit': {
                'enabled': True,
                'value': 0.2
            }
        }
    }


def compare_backtest_results(results: List[BacktestResult],
                            names: List[str]) -> pd.DataFrame:
    """
    Compare multiple backtest results
    
    Args:
        results: List of BacktestResult objects
        names: Names for each result
        
    Returns:
        Comparison DataFrame
    """
    metrics_list = [
        'total_return', 'cagr', 'sharpe_ratio', 'sortino_ratio',
        'max_drawdown', 'volatility', 'win_rate', 'profit_factor',
        'num_trades', 'turnover'
    ]
    
    comparison = []
    
    for name, result in zip(names, results):
        metrics = result.get_metrics(metrics_list)
        metrics['name'] = name
        comparison.append(metrics)
    
    df = pd.DataFrame(comparison)
    df = df.set_index('name')
    
    return df


def run_walk_forward_backtest(model, data: pd.DataFrame,
                              train_window_days: int = 504,
                              test_window_days: int = 63,
                              step_days: int = 21,
                              config: Optional[Dict] = None) -> List[BacktestResult]:
    """
    Run walk-forward backtesting
    
    Args:
        model: Model to test
        data: Market data
        train_window_days: Training window size
        test_window_days: Test window size
        step_days: Step size between windows
        config: Backtest configuration
        
    Returns:
        List of BacktestResult objects for each window
    """
    if config is None:
        config = create_backtest_config()
    
    backtester = Backtester(config)
    
    # Get all dates
    dates = sorted(data.index.get_level_values(0).unique())
    
    results = []
    
    # Walk forward
    start_idx = train_window_days
    
    while start_idx + test_window_days <= len(dates):
        # Define windows
        train_start = dates[start_idx - train_window_days]
        train_end = dates[start_idx - 1]
        test_start = dates[start_idx]
        test_end_idx = min(start_idx + test_window_days, len(dates) - 1)
        test_end = dates[test_end_idx]
        
        # Train model
        model.train(data, train_start, train_end)
        
        # Run backtest on test window
        result = backtester.run(model, data, test_start, test_end)
        results.append(result)
        
        # Step forward
        start_idx += step_days
    
    return results


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    """Example usage of backtest module"""
    
    import logging
    from datetime import datetime
    import numpy as np
    import pandas as pd
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    print("="*70)
    print("BACKTEST MODULE - EXAMPLE USAGE")
    print("="*70)
    
    # ========================================================================
    # Example 1: Create Sample Data and Model
    # ========================================================================
    
    print("\n📊 Creating sample data...")
    
    # Create synthetic market data
    dates = pd.date_range('2023-01-01', '2023-12-31', freq='D')
    tickers = ['AAPL', 'GOOGL', 'MSFT', 'AMZN', 'TSLA']
    
    data_list = []
    for ticker in tickers:
        np.random.seed(hash(ticker) % 2**32)
        n_days = len(dates)
        returns = np.random.normal(0.0005, 0.02, n_days)
        prices = 100 * np.exp(np.cumsum(returns))
        
        df = pd.DataFrame({
            'date': dates,
            'ticker': ticker,
            'open': prices * (1 + np.random.uniform(-0.01, 0.01, n_days)),
            'high': prices * (1 + np.random.uniform(0, 0.02, n_days)),
            'low': prices * (1 + np.random.uniform(-0.02, 0, n_days)),
            'close': prices,
            'volume': np.random.randint(1000000, 10000000, n_days),
            'adj_close': prices
        })
        data_list.append(df)
    
    data = pd.concat(data_list, ignore_index=True)
    data = data.set_index(['date', 'ticker'])
    
    print(f"✅ Created data: {data.shape[0]} rows, {len(tickers)} tickers")
    
    # ========================================================================
    # Example 2: Create Simple Model
    # ========================================================================
    
    print("\n🤖 Creating simple momentum model...")
    
    class SimpleMomentumModel:
        """Simple momentum strategy for testing"""
        
        def __init__(self, lookback: int = 20):
            self.lookback = lookback
            self.is_trained = True
        
        def train(self, data, start_date, end_date):
            """Training not needed for this simple model"""
            pass
        
        def predict(self, data, date, allow_retrain=True):
            """Generate predictions based on momentum"""
            if date not in data.index.get_level_values(0):
                return pd.DataFrame(columns=['signal', 'confidence'])
            
            # Get recent data
            lookback_date = date - pd.Timedelta(days=self.lookback * 2)
            recent_data = data.loc[
                (data.index.get_level_values(0) >= lookback_date) &
                (data.index.get_level_values(0) < date)
            ]
            
            # Calculate momentum for each ticker
            signals = []
            confidences = []
            tickers = data.loc[date].index.tolist()
            
            for ticker in tickers:
                ticker_data = recent_data.loc[
                    recent_data.index.get_level_values('ticker') == ticker
                ]
                
                if len(ticker_data) < self.lookback:
                    signals.append(0)
                    confidences.append(0.0)
                    continue
                
                # Calculate momentum (return over lookback period)
                prices = ticker_data['close'].iloc[-self.lookback:]
                momentum = (prices.iloc[-1] / prices.iloc[0]) - 1
                
                # Generate signal
                if momentum > 0.05:  # 5% threshold
                    signal = 1
                    confidence = min(momentum / 0.2, 1.0)
                elif momentum < -0.05:
                    signal = -1
                    confidence = min(abs(momentum) / 0.2, 1.0)
                else:
                    signal = 0
                    confidence = 0.0
                
                signals.append(signal)
                confidences.append(confidence)
            
            return pd.DataFrame({
                'signal': signals,
                'confidence': confidences
            }, index=tickers)
    
    model = SimpleMomentumModel(lookback=20)
    print("✅ Model created")
    
    # ========================================================================
    # Example 3: Run Simple Backtest
    # ========================================================================
    
    print("\n🔄 Running backtest...")
    
    # Create backtest configuration
    config = create_backtest_config(
        initial_capital=100000,
        commission_rate=0.001,
        slippage_rate=0.0005,
        position_sizing="equal_weight",
        max_positions=5,
        long_only=True
    )
    
    # Create backtester
    backtester = Backtester(config)
    
    # Run backtest
    result = backtester.run(
        model=model,
        data=data,
        start_date=datetime(2023, 3, 1),
        end_date=datetime(2023, 12, 31)
    )
    
    print("✅ Backtest complete")
    
    # ========================================================================
    # Example 4: Analyze Results
    # ========================================================================
    
    print("\n📈 Performance Metrics:")
    print("-" * 70)
    
    metrics = result.get_metrics([
        'total_return', 'cagr', 'sharpe_ratio', 'max_drawdown',
        'volatility', 'win_rate', 'profit_factor', 'num_trades'
    ])
    
    for metric, value in metrics.items():
        if 'return' in metric or 'drawdown' in metric or 'volatility' in metric or 'rate' in metric:
            print(f"  {metric:20s}: {value*100:>8.2f}%")
        else:
            print(f"  {metric:20s}: {value:>8.2f}")
    
    # ========================================================================
    # Example 5: Trade Analysis
    # ========================================================================
    
    print("\n📊 Trade Statistics:")
    print("-" * 70)
    
    trades = result.get_trades()
    
    if len(trades) > 0:
        winning_trades = trades[trades['pnl'] > 0]
        losing_trades = trades[trades['pnl'] < 0]
        
        print(f"  Total Trades: {len(trades)}")
        print(f"  Winning Trades: {len(winning_trades)} ({len(winning_trades)/len(trades)*100:.1f}%)")
        print(f"  Losing Trades: {len(losing_trades)} ({len(losing_trades)/len(trades)*100:.1f}%)")
        
        if len(winning_trades) > 0:
            print(f"  Average Win: ${winning_trades['pnl'].mean():.2f}")
            print(f"  Largest Win: ${winning_trades['pnl'].max():.2f}")
        
        if len(losing_trades) > 0:
            print(f"  Average Loss: ${losing_trades['pnl'].mean():.2f}")
            print(f"  Largest Loss: ${losing_trades['pnl'].min():.2f}")
        
        print(f"  Average Holding Period: {trades['holding_period'].mean():.1f} days")
    
    # ========================================================================
    # Example 6: Portfolio Evolution
    # ========================================================================
    
    print("\n💼 Portfolio Evolution:")
    print("-" * 70)
    
    portfolio_hist = result.get_portfolio_history()
    
    print(f"  Initial Capital: ${config['portfolio']['initial_capital']:,.2f}")
    print(f"  Final Equity: ${portfolio_hist['equity'].iloc[-1]:,.2f}")
    print(f"  Peak Equity: ${portfolio_hist['equity'].max():,.2f}")
    print(f"  Average Positions: {portfolio_hist['num_positions'].mean():.1f}")
    print(f"  Max Positions: {portfolio_hist['num_positions'].max():.0f}")
    
    # ========================================================================
    # Example 7: Export Results
    # ========================================================================
    
    print("\n💾 Exporting Results:")
    print("-" * 70)
    
    # Create output directory
    output_dir = Path("results/backtest_example")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Export to JSON
    result.to_json(str(output_dir / "results.json"))
    print(f"  ✅ Saved JSON to {output_dir / 'results.json'}")
    
    # Save result object
    result.save(str(output_dir / "result.pkl"))
    print(f"  ✅ Saved result object to {output_dir / 'result.pkl'}")
    
    print("\n" + "="*70)
    print("✅ BACKTEST MODULE EXAMPLE COMPLETE")
    print("="*70)
    
    print("\n📌 Next Steps:")
    print("  1. Run with real model implementations")
    print("  2. Compare multiple strategies")
    print("  3. Generate visualization reports")
    print("  4. Perform walk-forward analysis")
    print("  5. Optimize hyperparameters based on backtest results")
