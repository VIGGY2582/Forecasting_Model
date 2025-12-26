"""
Run Visualization Demo

This script demonstrates the visualization functions with sample data.
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

# Add the parent directory to the path to import our modules
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.visualize import plot_time_series, plot_forecast, plot_forecast_with_intervals

def create_sample_data():
    """Generate sample time series data."""
    # Create date range
    end_date = datetime.now()
    start_date = end_date - timedelta(days=180)  # 6 months of data
    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    
    # Generate sample sales data with trend and seasonality
    np.random.seed(42)
    n = len(dates)
    trend = np.linspace(100, 200, n)  # Increasing trend
    seasonality = 50 * np.sin(2 * np.pi * np.arange(n) / 30)  # Monthly seasonality
    noise = np.random.normal(0, 10, n)
    sales = trend + seasonality + noise
    sales = np.maximum(sales, 0)  # No negative sales
    
    # Create DataFrame
    df = pd.DataFrame({
        'date': dates,
        'sales': sales.astype(int)
    })
    
    return df

def main():
    print("Starting visualization demo...")
    print("Generating sample data...")
    
    # Create sample data
    df = create_sample_data()
    
    # Create a simple train-test split (80-20)
    split_idx = int(len(df) * 0.8)
    train = df.iloc[:split_idx]
    test = df.iloc[split_idx:]
    
    # Generate a simple forecast (in a real scenario, this would come from a model)
    last_train_value = train['sales'].iloc[-1]
    forecast_values = [last_train_value * (1 + 0.02 * i) for i in range(1, len(test) + 1)]
    
    # Create forecast DataFrame
    forecast = test.copy()
    forecast['forecast'] = forecast_values
    forecast['lower'] = [v * 0.9 for v in forecast_values]  # 10% lower bound
    forecast['upper'] = [v * 1.1 for v in forecast_values]  # 10% upper bound
    
    # Create figures directory if it doesn't exist
    os.makedirs('reports/figures', exist_ok=True)
    
    # 1. Plot time series
    print("Generating time series plot...")
    fig1 = plot_time_series(
        df,
        'date',
        'sales',
        title='Automobile Sales Over Time',
        ylabel='Number of Units Sold',
        save_path='reports/figures/sales_time_series.png',
        show=False
    )
    
    # 2. Plot forecast vs actuals
    print("Generating forecast plot...")
    fig2 = plot_forecast(
        history=train,
        forecast=forecast,
        time_col='date',
        actual_col='sales',
        forecast_col='forecast',
        title='Sales Forecast vs Actuals',
        ylabel='Number of Units Sold',
        save_path='reports/figures/forecast_plot.png',
        show=False
    )
    
    # 3. Plot forecast with prediction intervals
    print("Generating forecast plot with prediction intervals...")
    fig3 = plot_forecast_with_intervals(
        history=train,
        forecast=forecast,
        time_col='date',
        actual_col='sales',
        forecast_col='forecast',
        lower_col='lower',
        upper_col='upper',
        title='Sales Forecast with 80% Prediction Intervals',
        ylabel='Number of Units Sold',
        save_path='reports/figures/forecast_with_intervals.png',
        show=False
    )
    
    print("\nVisualization complete! Check the following files:")
    print("- reports/figures/sales_time_series.png")
    print("- reports/figures/forecast_plot.png")
    print("- reports/figures/forecast_with_intervals.png")
    
    # Show one of the plots
    plt.show()

if __name__ == "__main__":
    main()
