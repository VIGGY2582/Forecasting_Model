""
Data Exploration Script

This script performs exploratory data analysis on the automobile sales data.
Run this script directly to generate visualizations and analysis.
"""
import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Add the parent directory to the path to import our modules
sys.path.append(str(Path(__file__).parent.parent))
from src.visualize import plot_time_series, plot_seasonality, plot_residuals
from src.data_ingest import load_data
from src.data_cleaning import DataCleaner

# Set up paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / 'data'
RAW_DATA_DIR = DATA_DIR / 'raw'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'
REPORTS_DIR = BASE_DIR / 'reports'
FIGURES_DIR = REPORTS_DIR / 'figures'

# Create necessary directories
for directory in [FIGURES_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Set plot style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = [12, 6]
plt.rcParams['font.size'] = 12

def load_and_clean_data() -> pd.DataFrame:
    """Load and clean the data."""
    print("Looking for data files...")
    
    # Look for CSV files in the raw data directory
    data_files = list(RAW_DATA_DIR.glob('*.csv'))
    
    if not data_files:
        print(f"No CSV files found in {RAW_DATA_DIR}. Using sample data...")
        # Generate sample data if no files found
        date_rng = pd.date_range(start='2022-01-01', end='2023-01-01', freq='D')
        np.random.seed(42)
        trend = np.linspace(100, 200, len(date_rng))
        seasonality = 50 * np.sin(2 * np.pi * np.arange(len(date_rng)) / 365)
        noise = np.random.normal(0, 10, len(date_rng))
        sales = trend + seasonality + noise
        sales = np.maximum(sales, 0)  # No negative sales
        
        df = pd.DataFrame({
            'date': date_rng,
            'sales': sales.astype(int),
            'price': np.random.normal(25000, 5000, len(date_rng)).astype(int),
            'discount': np.random.uniform(0, 0.2, len(date_rng)).round(2)
        })
        
        # Save sample data
        sample_path = RAW_DATA_DIR / 'sample_sales_data.csv'
        df.to_csv(sample_path, index=False)
        print(f"Sample data saved to {sample_path}")
    else:
        # Load the first CSV file found
        file_path = data_files[0]
        print(f"Loading data from {file_path}...")
        df = load_data(str(file_path))
    
    # Clean the data
    print("Cleaning data...")
    cleaner = DataCleaner(date_col='date', target_col='sales')
    df_clean = cleaner.clean_data(df)
    
    # Save cleaned data
    clean_path = PROCESSED_DATA_DIR / 'cleaned_sales_data.csv'
    df_clean.to_csv(clean_path, index=False)
    print(f"Cleaned data saved to {clean_path}")
    
    return df_clean

def explore_data(df: pd.DataFrame) -> None:
    """Perform exploratory data analysis."""
    print("\n=== Basic Data Information ===")
    print(f"Number of records: {len(df)}")
    print(f"Date range: {df['date'].min().date()} to {df['date'].max().date()}")
    print("\nFirst 5 records:")
    print(df.head())
    print("\nData types:")
    print(df.dtypes)
    print("\nSummary statistics:")
    print(df.describe())
    
    # Plot time series
    print("\nGenerating time series plot...")
    fig = plot_time_series(
        df, 
        'date', 
        'sales', 
        title='Automobile Sales Over Time',
        ylabel='Number of Units Sold',
        save_path=FIGURES_DIR / 'sales_time_series.png',
        show=False
    )
    plt.close(fig)
    
    # Plot seasonal decomposition
    if len(df) >= 30:  # Need enough data points
        print("Generating seasonal decomposition...")
        try:
            fig = plot_seasonality(
                df,
                'date',
                'sales',
                freq='D',
                title='Seasonal Decomposition of Sales',
                save_path=FIGURES_DIR / 'seasonal_decomposition.png',
                show=False
            )
            plt.close(fig)
        except Exception as e:
            print(f"Could not generate seasonal decomposition: {str(e)}")
    
    # Plot distribution of sales
    print("Generating distribution plots...")
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    
    # Histogram
    sns.histplot(df['sales'], kde=True, ax=ax[0])
    ax[0].set_title('Distribution of Sales')
    ax[0].set_xlabel('Number of Units Sold')
    
    # Boxplot
    sns.boxplot(x=df['sales'], ax=ax[1])
    ax[1].set_title('Boxplot of Sales')
    ax[1].set_xlabel('Number of Units Sold')
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'sales_distribution.png', bbox_inches='tight', dpi=300)
    plt.close()
    
    # Correlation heatmap for numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) > 1:
        print("Generating correlation heatmap...")
        plt.figure(figsize=(10, 8))
        correlation = df[numeric_cols].corr()
        sns.heatmap(correlation, annot=True, cmap='coolwarm', center=0)
        plt.title('Correlation Heatmap')
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / 'correlation_heatmap.png', bbox_inches='tight', dpi=300)
        plt.close()
    
    print(f"\nExploratory analysis complete. Check the '{FIGURES_DIR}' directory for visualizations.")

def main():
    """Main function to run the exploration."""
    print("=" * 50)
    print("Automobile Sales Data Exploration")
    print("=" * 50)
    
    # Load and clean the data
    df = load_and_clean_data()
    
    # Perform exploratory analysis
    explore_data(df)
    
    print("\nExploration complete!")
    print(f"Check the following directories for outputs:")
    print(f"- Cleaned data: {PROCESSED_DATA_DIR}")
    print(f"- Visualizations: {FIGURES_DIR}")

if __name__ == "__main__":
    main()
