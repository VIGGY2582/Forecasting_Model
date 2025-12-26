"""
Visualization Module

This module provides functions for visualizing time series data and forecasts.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Optional, Union, Tuple
from datetime import datetime

# Set the style for plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = [12, 6]
plt.rcParams['font.size'] = 12

def plot_time_series(
    data: pd.DataFrame,
    time_col: str,
    value_col: str,
    title: str = 'Time Series Plot',
    xlabel: str = 'Date',
    ylabel: str = 'Value',
    save_path: Optional[str] = None,
    show: bool = True
) -> plt.Figure:
    """Plot a time series.
    
    Args:
        data: DataFrame containing the time series data
        time_col: Name of the time column
        value_col: Name of the value column
        title: Plot title
        xlabel: X-axis label
        ylabel: Y-axis label
        save_path: If provided, save the plot to this path
        show: Whether to display the plot
        
    Returns:
        Matplotlib Figure object
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Plot the time series
    ax.plot(data[time_col], data[value_col], label=value_col)
    
    # Customize the plot
    ax.set_title(title, fontsize=16, pad=20)
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.legend()
    
    # Rotate x-axis labels for better readability
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    # Save the plot if a path is provided
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    
    # Show the plot if requested
    if show:
        plt.show()
    
    return fig

def plot_forecast(
    history: pd.DataFrame,
    forecast: pd.DataFrame,
    time_col: str,
    actual_col: str,
    forecast_col: str,
    title: str = 'Forecast vs Actuals',
    xlabel: str = 'Date',
    ylabel: str = 'Value',
    save_path: Optional[str] = None,
    show: bool = True
) -> plt.Figure:
    """Plot forecasted values against actual values.
    
    Args:
        history: DataFrame containing historical data
        forecast: DataFrame containing forecasted values
        time_col: Name of the time column
        actual_col: Name of the actual values column
        forecast_col: Name of the forecasted values column
        title: Plot title
        xlabel: X-axis label
        ylabel: Y-axis label
        save_path: If provided, save the plot to this path
        show: Whether to display the plot
        
    Returns:
        Matplotlib Figure object
    """
    fig, ax = plt.subplots(figsize=(14, 7))
    
    # Plot historical data
    ax.plot(history[time_col], history[actual_col], 'b-', label='Historical')
    
    # Plot forecast
    ax.plot(forecast[time_col], forecast[forecast_col], 'r--', label='Forecast')
    
    # Add a vertical line to separate history and forecast
    if len(history) > 0 and len(forecast) > 0:
        last_hist_date = history[time_col].iloc[-1]
        y_min = min(history[actual_col].min(), forecast[forecast_col].min())
        y_max = max(history[actual_col].max(), forecast[forecast_col].max())
        ax.vlines(x=last_hist_date, ymin=y_min, ymax=y_max, 
                 colors='k', linestyles='dashed', alpha=0.5)
        ax.text(last_hist_date, y_max, 'Forecast Start', 
               rotation=90, verticalalignment='top')
    
    # Customize the plot
    ax.set_title(title, fontsize=16, pad=20)
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.legend()
    
    # Rotate x-axis labels for better readability
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    # Save the plot if a path is provided
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    
    # Show the plot if requested
    if show:
        plt.show()
    
    return fig

def plot_forecast_with_intervals(
    history: pd.DataFrame,
    forecast: pd.DataFrame,
    time_col: str,
    actual_col: str,
    forecast_col: str,
    lower_col: str,
    upper_col: str,
    title: str = 'Forecast with Prediction Intervals',
    xlabel: str = 'Date',
    ylabel: str = 'Value',
    save_path: Optional[str] = None,
    show: bool = True
) -> plt.Figure:
    """Plot forecasted values with prediction intervals.
    
    Args:
        history: DataFrame containing historical data
        forecast: DataFrame containing forecasted values and intervals
        time_col: Name of the time column
        actual_col: Name of the actual values column
        forecast_col: Name of the forecasted values column
        lower_col: Name of the lower bound column
        upper_col: Name of the upper bound column
        title: Plot title
        xlabel: X-axis label
        ylabel: Y-axis label
        save_path: If provided, save the plot to this path
        show: Whether to display the plot
        
    Returns:
        Matplotlib Figure object
    """
    fig, ax = plt.subplots(figsize=(14, 7))
    
    # Plot historical data
    ax.plot(history[time_col], history[actual_col], 'b-', label='Historical')
    
    # Plot forecast
    ax.plot(forecast[time_col], forecast[forecast_col], 'r--', label='Forecast')
    
    # Plot prediction intervals
    ax.fill_between(
        forecast[time_col],
        forecast[lower_col],
        forecast[upper_col],
        color='gray',
        alpha=0.2,
        label='95% Prediction Interval'
    )
    
    # Add a vertical line to separate history and forecast
    if len(history) > 0 and len(forecast) > 0:
        last_hist_date = history[time_col].iloc[-1]
        y_min = min(history[actual_col].min(), forecast[lower_col].min())
        y_max = max(history[actual_col].max(), forecast[upper_col].max())
        ax.vlines(x=last_hist_date, ymin=y_min, ymax=y_max, 
                 colors='k', linestyles='dashed', alpha=0.5)
        ax.text(last_hist_date, y_max, 'Forecast Start', 
               rotation=90, verticalalignment='top')
    
    # Customize the plot
    ax.set_title(title, fontsize=16, pad=20)
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.legend()
    
    # Rotate x-axis labels for better readability
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    # Save the plot if a path is provided
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    
    # Show the plot if requested
    if show:
        plt.show()
    
    return fig

def plot_seasonality(
    data: pd.DataFrame,
    time_col: str,
    value_col: str,
    freq: str = 'M',
    title: str = 'Seasonal Decomposition',
    save_path: Optional[str] = None,
    show: bool = True
) -> plt.Figure:
    """Plot seasonal decomposition of a time series.
    
    Args:
        data: DataFrame containing the time series data
        time_col: Name of the time column
        value_col: Name of the value column
        freq: Frequency of the time series ('D' for daily, 'M' for monthly, etc.)
        title: Plot title
        save_path: If provided, save the plot to this path
        show: Whether to display the plot
        
    Returns:
        Matplotlib Figure object
    """
    from statsmodels.tsa.seasonal import seasonal_decompose
    
    # Ensure the data is sorted by time
    data = data.sort_values(time_col).set_index(time_col)
    
    # Perform seasonal decomposition
    decomposition = seasonal_decompose(
        data[value_col], 
        model='additive',
        period=12 if freq == 'M' else 7 if freq == 'D' else 4
    )
    
    # Create subplots
    fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(12, 10))
    
    # Plot the original series
    decomposition.observed.plot(ax=ax1, title='Observed')
    
    # Plot the trend
    decomposition.trend.plot(ax=ax2, title='Trend')
    
    # Plot the seasonal component
    decomposition.seasonal.plot(ax=ax3, title='Seasonal')
    
    # Plot the residuals
    decomposition.resid.plot(ax=ax4, title='Residuals')
    
    # Adjust layout
    plt.tight_layout()
    plt.suptitle(title, y=1.02, fontsize=16)
    
    # Save the plot if a path is provided
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    
    # Show the plot if requested
    if show:
        plt.show()
    
    return fig

def plot_residuals(
    residuals: Union[np.ndarray, pd.Series],
    title: str = 'Residuals Analysis',
    save_path: Optional[str] = None,
    show: bool = True
) -> plt.Figure:
    """Plot residual analysis including histogram and Q-Q plot.
    
    Args:
        residuals: Array-like of residuals
        title: Plot title
        save_path: If provided, save the plot to this path
        show: Whether to display the plot
        
    Returns:
        Matplotlib Figure object
    """
    import scipy.stats as stats
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot histogram of residuals
    sns.histplot(residuals, kde=True, ax=ax1)
    ax1.set_title('Histogram of Residuals')
    ax1.set_xlabel('Residuals')
    
    # Plot Q-Q plot
    stats.probplot(residuals, dist="norm", plot=ax2)
    ax2.set_title('Q-Q Plot of Residuals')
    
    # Adjust layout
    plt.suptitle(title, fontsize=16, y=1.02)
    plt.tight_layout()
    
    # Save the plot if a path is provided
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    
    # Show the plot if requested
    if show:
        plt.show()
    
    return fig

def save_plot(fig: plt.Figure, path: str, **kwargs) -> None:
    """Save a matplotlib figure.
    
    Args:
        fig: Matplotlib Figure object
        path: Path to save the figure
        **kwargs: Additional arguments to pass to savefig
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, bbox_inches='tight', dpi=300, **kwargs)

def main():
    """Main function to demonstrate the module functionality."""
    print("Visualization module ready.")
    print("Available functions:")
    print("- plot_time_series(): Basic time series plot")
    print("- plot_forecast(): Plot forecast vs actuals")
    print("- plot_forecast_with_intervals(): Plot forecast with prediction intervals")
    print("- plot_seasonality(): Seasonal decomposition of a time series")
    print("- plot_residuals(): Residual analysis plots")
    print("- save_plot(): Save a matplotlib figure")
    
    print("\nExample usage:")
    print("  import pandas as pd")
    print("  from datetime import datetime")
    print("  from visualize import plot_time_series")
    print("  ")
    print("  # Create sample data")
    print("  dates = pd.date_range(start='2023-01-01', periods=100, freq='D')")
    print("  values = np.random.randn(100).cumsum() + 100")
    print("  df = pd.DataFrame({'date': dates, 'value': values})")
    print("  ")
    print("  # Plot the time series")
    print("  plot_time_series(df, 'date', 'value', title='Sample Time Series')")

if __name__ == "__main__":
    main()
