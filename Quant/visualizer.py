"""
Visualization Utilities - Complete Implementation
==================================================

Comprehensive visualization tools for backtesting results, model performance,
and portfolio analysis. Generates interactive HTML plots using Plotly.
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Optional, Tuple, Union, Any
from pathlib import Path
from datetime import datetime
import json

# Import plotting libraries
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.io as pio


# ============================================================================
# VISUALIZATION CONFIG
# ============================================================================

class VisualizationConfig:
    """Default configuration for visualizations."""
    
    # Color schemes
    COLORS = {
        'primary': '#1f77b4',
        'secondary': '#ff7f0e',
        'success': '#2ca02c',
        'danger': '#d62728',
        'warning': '#ff9800',
        'info': '#17a2b8',
        'neutral': '#7f7f7f',
        'background': '#ffffff',
        'grid': '#e0e0e0'
    }
    
    # Default template
    TEMPLATE = 'plotly_white'
    
    # Default dimensions
    DEFAULT_WIDTH = 1200
    DEFAULT_HEIGHT = 600
    
    # Font settings
    FONT_FAMILY = 'Arial, sans-serif'
    FONT_SIZE = 12
    TITLE_FONT_SIZE = 16


# ============================================================================
# BASE VISUALIZER
# ============================================================================

class BaseVisualizer:
    """Base class for all visualizers."""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize visualizer.
        
        Args:
            config: Optional configuration dictionary
        """
        self.config = config or {}
        self.logger = logging.getLogger(__name__)
        
        # Set default template
        pio.templates.default = self.config.get('template', VisualizationConfig.TEMPLATE)
        
        # Output directory
        self.output_dir = Path(self.config.get('output_dir', 'results/plots'))
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def save_plot(self, fig: go.Figure, filename: str,
                  include_plotlyjs: str = 'cdn') -> str:
        """
        Save plotly figure to HTML file.
        
        Args:
            fig: Plotly figure
            filename: Output filename
            include_plotlyjs: How to include plotly.js ('cdn', True, False)
            
        Returns:
            Path to saved file
        """
        output_path = self.output_dir / filename
        
        fig.write_html(
            str(output_path),
            include_plotlyjs=include_plotlyjs,
            config={'displayModeBar': True, 'displaylogo': False}
        )
        
        self.logger.info(f"Saved plot to {output_path}")
        
        return str(output_path)
    
    def _apply_common_layout(self, fig: go.Figure, title: str,
                            xaxis_title: str = "", yaxis_title: str = "",
                            height: Optional[int] = None,
                            width: Optional[int] = None) -> go.Figure:
        """Apply common layout settings to figure."""
        
        fig.update_layout(
            title={
                'text': title,
                'x': 0.5,
                'xanchor': 'center',
                'font': {'size': VisualizationConfig.TITLE_FONT_SIZE}
            },
            xaxis_title=xaxis_title,
            yaxis_title=yaxis_title,
            height=height or VisualizationConfig.DEFAULT_HEIGHT,
            width=width or VisualizationConfig.DEFAULT_WIDTH,
            font={'family': VisualizationConfig.FONT_FAMILY, 'size': VisualizationConfig.FONT_SIZE},
            hovermode='x unified',
            showlegend=True,
            legend=dict(
                yanchor="top",
                y=0.99,
                xanchor="left",
                x=0.01
            )
        )
        
        return fig


# ============================================================================
# PORTFOLIO PERFORMANCE VISUALIZER
# ============================================================================

class PortfolioVisualizer(BaseVisualizer):
    """Visualize portfolio performance metrics."""
    
    def plot_equity_curve(self, portfolio_values: pd.Series,
                         benchmark_values: Optional[pd.Series] = None,
                         title: str = "Portfolio Equity Curve",
                         show_drawdown: bool = True) -> go.Figure:
        """
        Plot portfolio equity curve with optional benchmark comparison.
        
        Args:
            portfolio_values: Portfolio values over time
            benchmark_values: Optional benchmark values
            title: Plot title
            show_drawdown: Whether to show drawdown subplot
            
        Returns:
            Plotly figure
        """
        if show_drawdown:
            fig = make_subplots(
                rows=2, cols=1,
                row_heights=[0.7, 0.3],
                subplot_titles=('Equity Curve', 'Drawdown'),
                vertical_spacing=0.1,
                shared_xaxes=True
            )
        else:
            fig = go.Figure()
        
        # Plot portfolio equity
        fig.add_trace(
            go.Scatter(
                x=portfolio_values.index,
                y=portfolio_values.values,
                mode='lines',
                name='Portfolio',
                line=dict(color=VisualizationConfig.COLORS['primary'], width=2),
                hovertemplate='%{y:,.2f}<extra></extra>'
            ),
            row=1, col=1 if show_drawdown else None
        )
        
        # Plot benchmark if provided
        if benchmark_values is not None:
            fig.add_trace(
                go.Scatter(
                    x=benchmark_values.index,
                    y=benchmark_values.values,
                    mode='lines',
                    name='Benchmark',
                    line=dict(color=VisualizationConfig.COLORS['secondary'], width=2, dash='dash'),
                    hovertemplate='%{y:,.2f}<extra></extra>'
                ),
                row=1, col=1 if show_drawdown else None
            )
        
        # Calculate and plot drawdown
        if show_drawdown:
            cumulative = portfolio_values
            running_max = cumulative.expanding().max()
            drawdown = (cumulative - running_max) / running_max
            
            fig.add_trace(
                go.Scatter(
                    x=drawdown.index,
                    y=drawdown.values * 100,
                    mode='lines',
                    name='Drawdown',
                    fill='tozeroy',
                    line=dict(color=VisualizationConfig.COLORS['danger'], width=1),
                    hovertemplate='%{y:.2f}%<extra></extra>'
                ),
                row=2, col=1
            )
        
        # Update layout
        if show_drawdown:
            fig.update_xaxes(title_text="Date", row=2, col=1)
            fig.update_yaxes(title_text="Portfolio Value ($)", row=1, col=1)
            fig.update_yaxes(title_text="Drawdown (%)", row=2, col=1)
        else:
            self._apply_common_layout(fig, title, "Date", "Portfolio Value ($)")
        
        fig.update_layout(
            title=title,
            height=800 if show_drawdown else VisualizationConfig.DEFAULT_HEIGHT,
            hovermode='x unified'
        )
        
        return fig
    
    def plot_returns_distribution(self, returns: pd.Series,
                                  title: str = "Returns Distribution",
                                  bins: int = 50,
                                  show_normal: bool = True) -> go.Figure:
        """
        Plot distribution of returns.
        
        Args:
            returns: Return series
            title: Plot title
            bins: Number of histogram bins
            show_normal: Whether to overlay normal distribution
            
        Returns:
            Plotly figure
        """
        fig = go.Figure()
        
        # Histogram
        fig.add_trace(
            go.Histogram(
                x=returns.values * 100,
                nbinsx=bins,
                name='Returns',
                marker_color=VisualizationConfig.COLORS['primary'],
                opacity=0.7,
                hovertemplate='Return: %{x:.2f}%<br>Count: %{y}<extra></extra>'
            )
        )
        
        # Overlay normal distribution if requested
        if show_normal:
            mean = returns.mean() * 100
            std = returns.std() * 100
            
            x = np.linspace(returns.min() * 100, returns.max() * 100, 100)
            y = (1 / (std * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mean) / std) ** 2)
            
            # Scale to match histogram
            y_scaled = y * len(returns) * (returns.max() - returns.min()) * 100 / bins
            
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=y_scaled,
                    mode='lines',
                    name='Normal Distribution',
                    line=dict(color=VisualizationConfig.COLORS['danger'], width=2, dash='dash'),
                    hovertemplate='%{x:.2f}%<extra></extra>'
                )
            )
        
        # Add vertical lines for mean and median
        fig.add_vline(
            x=returns.mean() * 100,
            line_dash="dash",
            line_color=VisualizationConfig.COLORS['success'],
            annotation_text=f"Mean: {returns.mean()*100:.2f}%",
            annotation_position="top"
        )
        
        self._apply_common_layout(fig, title, "Return (%)", "Frequency")
        
        return fig
    
    def plot_monthly_returns_heatmap(self, returns: pd.Series,
                                    title: str = "Monthly Returns Heatmap") -> go.Figure:
        """
        Plot heatmap of monthly returns.
        
        Args:
            returns: Daily returns series
            title: Plot title
            
        Returns:
            Plotly figure
        """
        # Resample to monthly returns
        monthly_returns = (1 + returns).resample('ME').prod() - 1
        
        # Create pivot table
        monthly_returns_df = pd.DataFrame({
            'return': monthly_returns.values * 100,
            'year': monthly_returns.index.year,
            'month': monthly_returns.index.month
        })
        
        pivot = monthly_returns_df.pivot(index='year', columns='month', values='return')
        
        # Month names
        month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                      'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        
        fig = go.Figure(data=go.Heatmap(
            z=pivot.values,
            x=month_names,
            y=pivot.index,
            colorscale='RdYlGn',
            zmid=0,
            text=pivot.values,
            texttemplate='%{text:.1f}%',
            textfont={"size": 10},
            colorbar=dict(title="Return (%)"),
            hovertemplate='Year: %{y}<br>Month: %{x}<br>Return: %{z:.2f}%<extra></extra>'
        ))
        
        self._apply_common_layout(fig, title, "Month", "Year")
        
        return fig
    
    def plot_rolling_metrics(self, returns: pd.Series,
                            window: int = 60,
                            metrics: List[str] = ['sharpe', 'volatility'],
                            title: str = "Rolling Metrics") -> go.Figure:
        """
        Plot rolling performance metrics.
        
        Args:
            returns: Returns series
            window: Rolling window size (days)
            metrics: List of metrics to plot
            title: Plot title
            
        Returns:
            Plotly figure
        """
        fig = make_subplots(
            rows=len(metrics), cols=1,
            subplot_titles=[m.replace('_', ' ').title() for m in metrics],
            vertical_spacing=0.1,
            shared_xaxes=True
        )
        
        for i, metric in enumerate(metrics, 1):
            if metric == 'sharpe':
                # Rolling Sharpe ratio
                rolling_mean = returns.rolling(window).mean()
                rolling_std = returns.rolling(window).std()
                rolling_sharpe = (rolling_mean / rolling_std) * np.sqrt(252)
                
                fig.add_trace(
                    go.Scatter(
                        x=rolling_sharpe.index,
                        y=rolling_sharpe.values,
                        mode='lines',
                        name='Sharpe Ratio',
                        line=dict(color=VisualizationConfig.COLORS['primary'], width=2),
                        hovertemplate='%{y:.2f}<extra></extra>'
                    ),
                    row=i, col=1
                )
                
                # Add horizontal line at 1.0 (good threshold)
                fig.add_hline(y=1.0, line_dash="dash", line_color="gray", row=i, col=1)
                
            elif metric == 'volatility':
                # Rolling volatility
                rolling_vol = returns.rolling(window).std() * np.sqrt(252) * 100
                
                fig.add_trace(
                    go.Scatter(
                        x=rolling_vol.index,
                        y=rolling_vol.values,
                        mode='lines',
                        name='Volatility',
                        line=dict(color=VisualizationConfig.COLORS['danger'], width=2),
                        hovertemplate='%{y:.2f}%<extra></extra>'
                    ),
                    row=i, col=1
                )
            
            elif metric == 'return':
                # Rolling return
                rolling_return = returns.rolling(window).sum() * 100
                
                fig.add_trace(
                    go.Scatter(
                        x=rolling_return.index,
                        y=rolling_return.values,
                        mode='lines',
                        name='Return',
                        line=dict(color=VisualizationConfig.COLORS['success'], width=2),
                        hovertemplate='%{y:.2f}%<extra></extra>'
                    ),
                    row=i, col=1
                )
        
        fig.update_xaxes(title_text="Date", row=len(metrics), col=1)
        fig.update_layout(
            title=title,
            height=300 * len(metrics),
            showlegend=False,
            hovermode='x unified'
        )
        
        return fig


# ============================================================================
# TRADE ANALYSIS VISUALIZER
# ============================================================================

class TradeVisualizer(BaseVisualizer):
    """Visualize trade-level analytics."""
    
    def plot_trade_analysis(self, trades: pd.DataFrame,
                           title: str = "Trade Analysis") -> go.Figure:
        """
        Plot comprehensive trade analysis.
        
        Args:
            trades: DataFrame with trade information
            title: Plot title
            
        Returns:
            Plotly figure
        """
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=(
                'P&L Distribution',
                'Win/Loss by Time',
                'Cumulative P&L',
                'Trade Duration vs P&L'
            ),
            specs=[
                [{"type": "histogram"}, {"type": "scatter"}],
                [{"type": "scatter"}, {"type": "scatter"}]
            ]
        )
        
        # 1. P&L Distribution
        fig.add_trace(
            go.Histogram(
                x=trades['pnl'],
                nbinsx=30,
                marker_color=VisualizationConfig.COLORS['primary'],
                name='P&L',
                hovertemplate='P&L: %{x:.2f}<br>Count: %{y}<extra></extra>'
            ),
            row=1, col=1
        )
        
        # 2. Win/Loss over time
        colors = [VisualizationConfig.COLORS['success'] if x > 0
                 else VisualizationConfig.COLORS['danger'] for x in trades['pnl']]
        
        fig.add_trace(
            go.Scatter(
                x=trades.index,
                y=trades['pnl'],
                mode='markers',
                marker=dict(color=colors, size=8),
                name='Trades',
                hovertemplate='Date: %{x}<br>P&L: %{y:.2f}<extra></extra>'
            ),
            row=1, col=2
        )
        
        # 3. Cumulative P&L
        cumulative_pnl = trades['pnl'].cumsum()
        
        fig.add_trace(
            go.Scatter(
                x=cumulative_pnl.index,
                y=cumulative_pnl.values,
                mode='lines',
                line=dict(color=VisualizationConfig.COLORS['primary'], width=2),
                name='Cumulative P&L',
                hovertemplate='%{y:,.2f}<extra></extra>'
            ),
            row=2, col=1
        )
        
        # 4. Trade Duration vs P&L
        if 'holding_period' in trades.columns:
            fig.add_trace(
                go.Scatter(
                    x=trades['holding_period'],
                    y=trades['pnl'],
                    mode='markers',
                    marker=dict(
                        color=trades['pnl'],
                        colorscale='RdYlGn',
                        showscale=True,
                        size=8
                    ),
                    name='Duration vs P&L',
                    hovertemplate='Duration: %{x} days<br>P&L: %{y:.2f}<extra></extra>'
                ),
                row=2, col=2
            )
        
        fig.update_layout(
            title=title,
            height=800,
            showlegend=False
        )
        
        return fig
    
    def plot_position_heatmap(self, positions: pd.DataFrame,
                             top_n: int = 20,
                             title: str = "Position Heatmap") -> go.Figure:
        """
        Plot heatmap of positions over time.
        
        Args:
            positions: DataFrame with positions (index=dates, columns=tickers)
            top_n: Number of top positions to show
            title: Plot title
            
        Returns:
            Plotly figure
        """
        # Select top N most traded tickers
        total_exposure = positions.abs().sum().sort_values(ascending=False)
        top_tickers = total_exposure.head(top_n).index
        
        positions_subset = positions[top_tickers]
        
        fig = go.Figure(data=go.Heatmap(
            z=positions_subset.T.values,
            x=positions_subset.index,
            y=positions_subset.columns,
            colorscale='RdYlGn',
            zmid=0,
            colorbar=dict(title="Position Value ($)"),
            hovertemplate='Date: %{x}<br>Ticker: %{y}<br>Position: %{z:,.0f}<extra></extra>'
        ))
        
        self._apply_common_layout(fig, title, "Date", "Ticker")
        fig.update_layout(height=max(400, top_n * 25))
        
        return fig


# ============================================================================
# MODEL COMPARISON VISUALIZER
# ============================================================================

class ModelComparisonVisualizer(BaseVisualizer):
    """Visualize comparisons between multiple models."""
    
    def plot_metric_comparison(self, results: Dict[str, Dict[str, float]],
                              metrics: List[str],
                              title: str = "Model Comparison") -> go.Figure:
        """
        Plot bar chart comparing metrics across models.
        
        Args:
            results: Dict mapping model names to their metrics
            metrics: List of metrics to compare
            title: Plot title
            
        Returns:
            Plotly figure
        """
        fig = go.Figure()
        
        model_names = list(results.keys())
        
        for metric in metrics:
            values = [results[model].get(metric, np.nan) for model in model_names]
            
            fig.add_trace(
                go.Bar(
                    name=metric.replace('_', ' ').title(),
                    x=model_names,
                    y=values,
                    text=[f'{v:.3f}' for v in values],
                    textposition='auto',
                    hovertemplate='%{y:.4f}<extra></extra>'
                )
            )
        
        self._apply_common_layout(fig, title, "Model", "Metric Value")
        fig.update_layout(barmode='group')
        
        return fig
    
    def plot_risk_return_scatter(self, results: Dict[str, Dict[str, float]],
                                return_metric: str = 'total_return',
                                risk_metric: str = 'volatility',
                                title: str = "Risk-Return Profile") -> go.Figure:
        """
        Plot risk vs return scatter.
        
        Args:
            results: Dict mapping model names to metrics
            return_metric: Metric for y-axis (return)
            risk_metric: Metric for x-axis (risk)
            title: Plot title
            
        Returns:
            Plotly figure
        """
        fig = go.Figure()
        
        for model_name, metrics in results.items():
            risk = metrics.get(risk_metric, np.nan)
            ret = metrics.get(return_metric, np.nan)
            
            fig.add_trace(
                go.Scatter(
                    x=[risk * 100],
                    y=[ret * 100],
                    mode='markers+text',
                    name=model_name,
                    text=[model_name],
                    textposition='top center',
                    marker=dict(size=15),
                    hovertemplate=f'{model_name}<br>Risk: %{{x:.2f}}%<br>Return: %{{y:.2f}}%<extra></extra>'
                )
            )
        
        self._apply_common_layout(
            fig, title,
            f"{risk_metric.replace('_', ' ').title()} (%)",
            f"{return_metric.replace('_', ' ').title()} (%)"
        )
        
        return fig
    
    def plot_equity_curves_comparison(self, portfolio_values_dict: Dict[str, pd.Series],
                                     title: str = "Portfolio Comparison") -> go.Figure:
        """
        Plot multiple equity curves for comparison.
        
        Args:
            portfolio_values_dict: Dict mapping names to portfolio value series
            title: Plot title
            
        Returns:
            Plotly figure
        """
        fig = go.Figure()
        
        colors = [
            VisualizationConfig.COLORS['primary'],
            VisualizationConfig.COLORS['secondary'],
            VisualizationConfig.COLORS['success'],
            VisualizationConfig.COLORS['danger'],
            VisualizationConfig.COLORS['warning'],
            VisualizationConfig.COLORS['info']
        ]
        
        for i, (name, values) in enumerate(portfolio_values_dict.items()):
            # Normalize to start at 100
            normalized = values / values.iloc[0] * 100
            
            fig.add_trace(
                go.Scatter(
                    x=normalized.index,
                    y=normalized.values,
                    mode='lines',
                    name=name,
                    line=dict(color=colors[i % len(colors)], width=2),
                    hovertemplate='%{y:.2f}<extra></extra>'
                )
            )
        
        self._apply_common_layout(fig, title, "Date", "Portfolio Value (Normalized to 100)")
        
        return fig


# ============================================================================
# HYPERPARAMETER TUNING VISUALIZER
# ============================================================================

class TuningVisualizer(BaseVisualizer):
    """Visualize hyperparameter tuning results."""
    
    def plot_optimization_history(self, trials: pd.DataFrame,
                                  metric_name: str = 'score',
                                  title: str = "Optimization History") -> go.Figure:
        """
        Plot optimization history showing best score over trials.
        
        Args:
            trials: DataFrame with trial results
            metric_name: Name of metric column
            title: Plot title
            
        Returns:
            Plotly figure
        """
        fig = go.Figure()
        
        # Plot all trial scores
        fig.add_trace(
            go.Scatter(
                x=trials.index,
                y=trials[metric_name],
                mode='markers',
                name='Trial Score',
                marker=dict(
                    color=VisualizationConfig.COLORS['neutral'],
                    size=6,
                    opacity=0.6
                ),
                hovertemplate='Trial: %{x}<br>Score: %{y:.4f}<extra></extra>'
            )
        )
        
        # Plot best score so far
        best_scores = trials[metric_name].cummax()
        
        fig.add_trace(
            go.Scatter(
                x=trials.index,
                y=best_scores,
                mode='lines',
                name='Best Score',
                line=dict(color=VisualizationConfig.COLORS['success'], width=3),
                hovertemplate='Best: %{y:.4f}<extra></extra>'
            )
        )
        
        self._apply_common_layout(fig, title, "Trial Number", "Score")
        
        return fig
    
    def plot_parameter_importance(self, importances: Dict[str, float],
                                  title: str = "Parameter Importance") -> go.Figure:
        """
        Plot parameter importance from tuning.
        
        Args:
            importances: Dict mapping parameter names to importance scores
            title: Plot title
            
        Returns:
            Plotly figure
        """
        # Sort by importance
        sorted_params = sorted(importances.items(), key=lambda x: x[1], reverse=True)
        params, scores = zip(*sorted_params)
        
        fig = go.Figure(
            go.Bar(
                x=list(scores),
                y=list(params),
                orientation='h',
                marker_color=VisualizationConfig.COLORS['primary'],
                text=[f'{s:.3f}' for s in scores],
                textposition='auto',
                hovertemplate='%{y}: %{x:.4f}<extra></extra>'
            )
        )
        
        self._apply_common_layout(fig, title, "Importance Score", "Parameter")
        
        return fig
    
    def plot_parallel_coordinates(self, trials: pd.DataFrame,
                                  parameters: List[str],
                                  metric_name: str = 'score',
                                  title: str = "Parallel Coordinates") -> go.Figure:
        """
        Plot parallel coordinates for hyperparameter relationships.
        
        Args:
            trials: DataFrame with trial results
            parameters: List of parameter names to include
            metric_name: Name of metric column
            title: Plot title
            
        Returns:
            Plotly figure
        """
        # Prepare dimensions
        dimensions = []
        
        for param in parameters:
            if param in trials.columns:
                dimensions.append(
                    dict(
                        label=param.replace('_', ' ').title(),
                        values=trials[param]
                    )
                )
        
        # Add metric as color
        dimensions.append(
            dict(
                label=metric_name.replace('_', ' ').title(),
                values=trials[metric_name]
            )
        )
        
        fig = go.Figure(data=
            go.Parcoords(
                line=dict(
                    color=trials[metric_name],
                    colorscale='Viridis',
                    showscale=True,
                    cmin=trials[metric_name].min(),
                    cmax=trials[metric_name].max()
                ),
                dimensions=dimensions
            )
        )
        
        fig.update_layout(
            title=title,
            height=600
        )
        
        return fig


# ============================================================================
# DASHBOARD GENERATOR
# ============================================================================

class DashboardGenerator(BaseVisualizer):
    """Generate comprehensive HTML dashboards."""
    
    def generate_backtest_dashboard(self,
                                   portfolio_values: pd.Series,
                                   returns: pd.Series,
                                   trades: pd.DataFrame,
                                   metrics: Dict[str, float],
                                   positions: Optional[pd.DataFrame] = None,
                                   benchmark_values: Optional[pd.Series] = None,
                                   output_filename: str = "backtest_dashboard.html") -> str:
        """
        Generate comprehensive backtest dashboard.
        
        Args:
            portfolio_values: Portfolio values over time
            returns: Returns series
            trades: Trades DataFrame
            metrics: Dictionary of calculated metrics
            positions: Optional positions DataFrame
            benchmark_values: Optional benchmark values
            output_filename: Output filename
            
        Returns:
            Path to generated dashboard
        """
        portfolio_viz = PortfolioVisualizer(self.config)
        trade_viz = TradeVisualizer(self.config)
        
        # Generate all plots
        plots = []
        
        # 1. Equity curve with drawdown
        equity_fig = portfolio_viz.plot_equity_curve(
            portfolio_values,
            benchmark_values,
            show_drawdown=True
        )
        plots.append(('Equity Curve', equity_fig.to_html(include_plotlyjs='cdn', div_id='equity')))
        
        # 2. Returns distribution
        returns_fig = portfolio_viz.plot_returns_distribution(returns)
        plots.append(('Returns Distribution', returns_fig.to_html(include_plotlyjs=False, div_id='returns_dist')))
        
        # 3. Monthly returns heatmap
        monthly_fig = portfolio_viz.plot_monthly_returns_heatmap(returns)
        plots.append(('Monthly Returns', monthly_fig.to_html(include_plotlyjs=False, div_id='monthly')))
        
        # 4. Rolling metrics
        rolling_fig = portfolio_viz.plot_rolling_metrics(returns, window=60)
        plots.append(('Rolling Metrics', rolling_fig.to_html(include_plotlyjs=False, div_id='rolling')))
        
        # 5. Trade analysis
        trade_fig = trade_viz.plot_trade_analysis(trades)
        plots.append(('Trade Analysis', trade_fig.to_html(include_plotlyjs=False, div_id='trades')))
        
        # 6. Position heatmap (if provided)
        if positions is not None:
            position_fig = trade_viz.plot_position_heatmap(positions)
            plots.append(('Position Heatmap', position_fig.to_html(include_plotlyjs=False, div_id='positions')))
        
        # Generate HTML dashboard
        html_content = self._generate_html_template(
            title="Backtest Dashboard",
            metrics=metrics,
            plots=plots
        )
        
        # Save dashboard
        output_path = self.output_dir / output_filename
        with open(output_path, 'w') as f:
            f.write(html_content)
        
        self.logger.info(f"Generated dashboard at {output_path}")
        return str(output_path)
    
    def generate_model_comparison_dashboard(self,
                                           results_dict: Dict[str, Dict],
                                           output_filename: str = "model_comparison_dashboard.html") -> str:
        """
        Generate dashboard comparing multiple models.
        
        Args:
            results_dict: Dict mapping model names to their results
                         Each result should contain 'portfolio_values', 'metrics', etc.
            output_filename: Output filename
            
        Returns:
            Path to generated dashboard
        """
        comparison_viz = ModelComparisonVisualizer(self.config)
        
        plots = []
        
        # 1. Extract metrics for comparison
        metrics_dict = {name: data['metrics'] for name, data in results_dict.items()}
        
        # Define key metrics to compare
        key_metrics = ['sharpe_ratio', 'total_return', 'max_drawdown', 'win_rate']
        
        # 2. Metric comparison bar chart
        metric_fig = comparison_viz.plot_metric_comparison(
            metrics_dict,
            key_metrics,
            title="Performance Metrics Comparison"
        )
        plots.append(('Metrics Comparison', metric_fig.to_html(include_plotlyjs='cdn', div_id='metrics')))
        
        # 3. Risk-return scatter
        risk_return_fig = comparison_viz.plot_risk_return_scatter(
            metrics_dict,
            return_metric='total_return',
            risk_metric='volatility'
        )
        plots.append(('Risk-Return Profile', risk_return_fig.to_html(include_plotlyjs=False, div_id='risk_return')))
        
        # 4. Equity curves comparison
        portfolio_values_dict = {name: data['portfolio_values']
                                for name, data in results_dict.items()}
        equity_fig = comparison_viz.plot_equity_curves_comparison(portfolio_values_dict)
        plots.append(('Equity Curves', equity_fig.to_html(include_plotlyjs=False, div_id='equity')))
        
        # 5. Metrics table
        metrics_summary = self._generate_metrics_table(metrics_dict)
        
        # Generate HTML
        html_content = self._generate_html_template(
            title="Model Comparison Dashboard",
            metrics=metrics_summary,
            plots=plots,
            is_comparison=True
        )
        
        output_path = self.output_dir / output_filename
        with open(output_path, 'w') as f:
            f.write(html_content)
        
        self.logger.info(f"Generated comparison dashboard at {output_path}")
        return str(output_path)
    
    def generate_tuning_dashboard(self,
                                 trials: pd.DataFrame,
                                 best_params: Dict[str, Any],
                                 parameter_importance: Dict[str, float],
                                 output_filename: str = "tuning_dashboard.html") -> str:
        """
        Generate hyperparameter tuning dashboard.
        
        Args:
            trials: DataFrame with trial results
            best_params: Dictionary of best parameters found
            parameter_importance: Dictionary of parameter importance scores
            output_filename: Output filename
            
        Returns:
            Path to generated dashboard
        """
        tuning_viz = TuningVisualizer(self.config)
        
        plots = []
        
        # 1. Optimization history
        opt_fig = tuning_viz.plot_optimization_history(trials)
        plots.append(('Optimization History', opt_fig.to_html(include_plotlyjs='cdn', div_id='opt_history')))
        
        # 2. Parameter importance
        importance_fig = tuning_viz.plot_parameter_importance(parameter_importance)
        plots.append(('Parameter Importance', importance_fig.to_html(include_plotlyjs=False, div_id='importance')))
        
        # 3. Parallel coordinates (if we have numeric parameters)
        numeric_params = [col for col in trials.columns
                         if col not in ['score', 'trial_number'] and pd.api.types.is_numeric_dtype(trials[col])]
        
        if len(numeric_params) >= 2:
            parallel_fig = tuning_viz.plot_parallel_coordinates(
                trials,
                numeric_params[:6],  # Limit to 6 parameters for readability
                metric_name='score'
            )
            plots.append(('Parameter Relationships', parallel_fig.to_html(include_plotlyjs=False, div_id='parallel')))
        
        # Generate HTML with best parameters highlighted
        html_content = self._generate_html_template(
            title="Hyperparameter Tuning Dashboard",
            metrics={'Best Parameters': best_params},
            plots=plots,
            is_tuning=True
        )
        
        output_path = self.output_dir / output_filename
        with open(output_path, 'w') as f:
            f.write(html_content)
        
        self.logger.info(f"Generated tuning dashboard at {output_path}")
        return str(output_path)
    
    def _generate_html_template(self,
                               title: str,
                               metrics: Dict[str, Any],
                               plots: List[Tuple[str, str]],
                               is_comparison: bool = False,
                               is_tuning: bool = False) -> str:
        """
        Generate HTML template for dashboard.
        
        Args:
            title: Dashboard title
            metrics: Dictionary of metrics to display
            plots: List of (plot_title, plot_html) tuples
            is_comparison: Whether this is a comparison dashboard
            is_tuning: Whether this is a tuning dashboard
            
        Returns:
            Complete HTML string
        """
        # Generate metrics HTML
        if is_comparison:
            metrics_html = self._generate_comparison_metrics_html(metrics)
        elif is_tuning:
            metrics_html = self._generate_tuning_metrics_html(metrics)
        else:
            metrics_html = self._generate_standard_metrics_html(metrics)
        
        # Generate plots HTML
        plots_html = ""
        for plot_title, plot_html in plots:
            plots_html += f"""
            <div class="plot-container">
                <h3>{plot_title}</h3>
                {plot_html}
            </div>
            """
        
        # Complete HTML
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="utf-8">
            <title>{title}</title>
            <style>
                body {{
                    font-family: Arial, sans-serif;
                    margin: 0;
                    padding: 20px;
                    background-color: #f5f5f5;
                }}
                
                .header {{
                    background-color: #1f77b4;
                    color: white;
                    padding: 20px;
                    margin-bottom: 20px;
                    border-radius: 5px;
                    text-align: center;
                }}
                
                .header h1 {{
                    margin: 0;
                    font-size: 32px;
                }}
                
                .header .timestamp {{
                    margin-top: 10px;
                    font-size: 14px;
                    opacity: 0.9;
                }}
                
                .metrics-container {{
                    background-color: white;
                    padding: 20px;
                    margin-bottom: 20px;
                    border-radius: 5px;
                    box-shadow: 0 2px 4px rgba(0,0,0,0.1);
                }}
                
                .metrics-grid {{
                    display: grid;
                    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                    gap: 15px;
                    margin-top: 15px;
                }}
                
                .metric-card {{
                    background-color: #f8f9fa;
                    padding: 15px;
                    border-radius: 5px;
                    border-left: 4px solid #1f77b4;
                }}
                
                .metric-card .metric-label {{
                    font-size: 12px;
                    color: #666;
                    text-transform: uppercase;
                    margin-bottom: 5px;
                }}
                
                .metric-card .metric-value {{
                    font-size: 24px;
                    font-weight: bold;
                    color: #333;
                }}
                
                .plot-container {{
                    background-color: white;
                    padding: 20px;
                    margin-bottom: 20px;
                    border-radius: 5px;
                    box-shadow: 0 2px 4px rgba(0,0,0,0.1);
                }}
                
                .plot-container h3 {{
                    margin-top: 0;
                    color: #333;
                    border-bottom: 2px solid #1f77b4;
                    padding-bottom: 10px;
                }}
                
                table {{
                    width: 100%;
                    border-collapse: collapse;
                    margin-top: 10px;
                }}
                
                table th {{
                    background-color: #1f77b4;
                    color: white;
                    padding: 12px;
                    text-align: left;
                }}
                
                table td {{
                    padding: 10px;
                    border-bottom: 1px solid #ddd;
                }}
                
                table tr:hover {{
                    background-color: #f5f5f5;
                }}
                
                .footer {{
                    text-align: center;
                    padding: 20px;
                    color: #666;
                    font-size: 12px;
                }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>{title}</h1>
                <div class="timestamp">Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</div>
            </div>
            
            <div class="metrics-container">
                <h2>Performance Summary</h2>
                {metrics_html}
            </div>
            
            {plots_html}
            
            <div class="footer">
                Generated by Quantitative Trading Framework
            </div>
        </body>
        </html>
        """
        
        return html
    
    def _generate_standard_metrics_html(self, metrics: Dict[str, float]) -> str:
        """Generate HTML for standard metrics display."""
        metrics_html = '<div class="metrics-grid">'
        
        for metric_name, value in metrics.items():
            formatted_value = self._format_metric_value(metric_name, value)
            
            metrics_html += f"""
            <div class="metric-card">
                <div class="metric-label">{metric_name.replace('_', ' ').title()}</div>
                <div class="metric-value">{formatted_value}</div>
            </div>
            """
        
        metrics_html += '</div>'
        return metrics_html
    
    def _generate_comparison_metrics_html(self, metrics_dict: Dict[str, Dict[str, float]]) -> str:
        """Generate HTML for model comparison metrics."""
        # Create table
        if not metrics_dict:
            return "<p>No metrics available</p>"
        
        # Get all unique metrics
        all_metrics = set()
        for model_metrics in metrics_dict.values():
            all_metrics.update(model_metrics.keys())
        
        all_metrics = sorted(list(all_metrics))
        model_names = list(metrics_dict.keys())
        
        html = '<table><thead><tr><th>Metric</th>'
        for model_name in model_names:
            html += f'<th>{model_name}</th>'
        html += '</tr></thead><tbody>'
        
        for metric in all_metrics:
            html += f'<tr><td><strong>{metric.replace("_", " ").title()}</strong></td>'
            for model_name in model_names:
                value = metrics_dict[model_name].get(metric, np.nan)
                formatted = self._format_metric_value(metric, value)
                html += f'<td>{formatted}</td>'
            html += '</tr>'
        
        html += '</tbody></table>'
        return html
    
    def _generate_tuning_metrics_html(self, best_params: Dict[str, Any]) -> str:
        """Generate HTML for tuning results."""
        if 'Best Parameters' in best_params:
            best_params = best_params['Best Parameters']
        
        html = '<table><thead><tr><th>Parameter</th><th>Best Value</th></tr></thead><tbody>'
        
        for param_name, value in best_params.items():
            html += f'<tr><td><strong>{param_name.replace("_", " ").title()}</strong></td>'
            html += f'<td>{value}</td></tr>'
        
        html += '</tbody></table>'
        return html
    
    def _generate_metrics_table(self, metrics_dict: Dict[str, Dict[str, float]]) -> Dict[str, Dict[str, float]]:
        """Create summary table of metrics across models."""
        return metrics_dict
    
    def _format_metric_value(self, metric_name: str, value: Any) -> str:
        """Format metric value for display."""
        if pd.isna(value):
            return "N/A"
        
        # Percentage metrics
        if any(x in metric_name.lower() for x in ['return', 'drawdown', 'rate', 'ratio', 'volatility']):
            if 'ratio' in metric_name.lower():
                return f"{value:.3f}"
            return f"{value * 100:.2f}%"
        
        # Count metrics
        if any(x in metric_name.lower() for x in ['count', 'trades', 'days']):
            return f"{int(value):,}"
        
        # Dollar amounts
        if any(x in metric_name.lower() for x in ['value', 'capital', 'pnl']):
            return f"${value:,.2f}"
        
        # Default float formatting
        if isinstance(value, (int, float)):
            return f"{value:.4f}"
        
        return str(value)


# ============================================================================
# CONVENIENCE FUNCTIONS
# ============================================================================

def create_backtest_dashboard(portfolio_values: pd.Series,
                              returns: pd.Series,
                              trades: pd.DataFrame,
                              metrics: Dict[str, float],
                              positions: Optional[pd.DataFrame] = None,
                              benchmark_values: Optional[pd.Series] = None,
                              output_path: str = "results/plots/backtest_dashboard.html",
                              config: Optional[Dict] = None) -> str:
    """
    Convenience function to create a backtest dashboard.
    
    Args:
        portfolio_values: Portfolio values over time
        returns: Returns series
        trades: Trades DataFrame
        metrics: Dictionary of metrics
        positions: Optional positions DataFrame
        benchmark_values: Optional benchmark values
        output_path: Output file path
        config: Optional visualization config
        
    Returns:
        Path to generated dashboard
    """
    dashboard = DashboardGenerator(config)
    return dashboard.generate_backtest_dashboard(
        portfolio_values=portfolio_values,
        returns=returns,
        trades=trades,
        metrics=metrics,
        positions=positions,
        benchmark_values=benchmark_values,
        output_filename=Path(output_path).name
    )


def compare_models(results_dict: Dict[str, Dict],
                  output_path: str = "results/plots/model_comparison.html",
                  config: Optional[Dict] = None) -> str:
    """
    Convenience function to create a model comparison dashboard.
    
    Args:
        results_dict: Dictionary mapping model names to results
        output_path: Output file path
        config: Optional visualization config
        
    Returns:
        Path to generated dashboard
    """
    dashboard = DashboardGenerator(config)
    return dashboard.generate_model_comparison_dashboard(
        results_dict=results_dict,
        output_filename=Path(output_path).name
    )


def create_tuning_dashboard(trials: pd.DataFrame,
                           best_params: Dict[str, Any],
                           parameter_importance: Dict[str, float],
                           output_path: str = "results/plots/tuning_dashboard.html",
                           config: Optional[Dict] = None) -> str:
    """
    Convenience function to create a tuning dashboard.
    
    Args:
        trials: DataFrame with trial results
        best_params: Best parameters found
        parameter_importance: Parameter importance scores
        output_path: Output file path
        config: Optional visualization config
        
    Returns:
        Path to generated dashboard
    """
    dashboard = DashboardGenerator(config)
    return dashboard.generate_tuning_dashboard(
        trials=trials,
        best_params=best_params,
        parameter_importance=parameter_importance,
        output_filename=Path(output_path).name
    )


# ============================================================================
# TESTING
# ============================================================================

if __name__ == "__main__":
    # Example usage and testing
    import logging
    
    logging.basicConfig(level=logging.INFO)
    
    # Generate sample data
    dates = pd.date_range('2023-01-01', '2023-12-31', freq='D')
    
    # Sample portfolio values
    portfolio_values = pd.Series(
        100000 * (1 + np.random.randn(len(dates)).cumsum() * 0.01),
        index=dates
    )
    
    # Sample returns
    returns = portfolio_values.pct_change().fillna(0)
    
    # Sample trades
    n_trades = 50
    trade_dates = np.random.choice(dates, n_trades)
    trades = pd.DataFrame({
        'pnl': np.random.randn(n_trades) * 1000,
        'holding_period': np.random.randint(1, 30, n_trades)
    }, index=trade_dates)
    
    # Sample metrics
    metrics = {
        'total_return': 0.15,
        'sharpe_ratio': 1.5,
        'max_drawdown': -0.12,
        'win_rate': 0.58,
        'total_trades': n_trades
    }
    
    # Create dashboard
    print("Creating backtest dashboard...")
    dashboard_path = create_backtest_dashboard(
        portfolio_values=portfolio_values,
        returns=returns,
        trades=trades,
        metrics=metrics
    )
    
    print(f"Dashboard created at: {dashboard_path}")
    print("Open the file in a web browser to view the interactive dashboard.")
