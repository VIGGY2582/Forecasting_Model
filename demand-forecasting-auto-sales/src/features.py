"""
Feature Engineering Module

This module handles feature creation and transformation for time series forecasting.
"""
import pandas as pd
import numpy as np
from typing import List, Optional

class FeatureEngineer:
    """Class for creating and managing features for time series forecasting."""
    
    def __init__(self, date_col: str = 'date', target_col: str = 'sales'):
        """
        Initialize the FeatureEngineer.
        
        Args:
            date_col (str): Name of the date column
            target_col (str): Name of the target variable column
        """
        self.date_col = date_col
        self.target_col = target_col
    
    def create_date_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create date-based features from the date column.
        
        Args:
            df (pd.DataFrame): Input DataFrame with a date column
            
        Returns:
            pd.DataFrame: DataFrame with added date features
        """
        df = df.copy()
        
        # Basic date features
        df['year'] = df[self.date_col].dt.year
        df['month'] = df[self.date_col].dt.month
        df['day'] = df[self.date_col].dt.day
        df['day_of_week'] = df[self.date_col].dt.dayofweek
        df['day_of_year'] = df[self.date_col].dt.dayofyear
        df['week_of_year'] = df[self.date_col].dt.isocalendar().week
        df['quarter'] = df[self.date_col].dt.quarter
        
        # Cyclical encoding for month and day of week
        df['month_sin'] = np.sin(2 * np.pi * df['month']/12)
        df['month_cos'] = np.cos(2 * np.pi * df['month']/12)
        df['day_sin'] = np.sin(2 * np.pi * df['day_of_week']/7)
        df['day_cos'] = np.cos(2 * np.pi * df['day_of_week']/7)
        
        return df
    
    def create_lag_features(
        self, 
        df: pd.DataFrame, 
        lags: List[int] = [1, 7, 14, 30], 
        column: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Create lag features for the specified column.
        
        Args:
            df (pd.DataFrame): Input DataFrame
            lags (List[int]): List of lag values to create
            column (str): Column to create lags for (defaults to target_col)
            
        Returns:
            pd.DataFrame: DataFrame with added lag features
        """
        if column is None:
            column = self.target_col
            
        df = df.copy()
        
        for lag in lags:
            df[f'{column}_lag_{lag}'] = df[column].shift(lag)
            
        return df
    
    def create_rolling_features(
        self, 
        df: pd.DataFrame, 
        windows: List[int] = [7, 14, 30],
        column: Optional[str] = None,
        agg_funcs: List[str] = ['mean', 'std']
    ) -> pd.DataFrame:
        """
        Create rolling window features for the specified column.
        
        Args:
            df (pd.DataFrame): Input DataFrame
            windows (List[int]): List of window sizes
            column (str): Column to create rolling features for (defaults to target_col)
            agg_funcs (List[str]): List of aggregation functions to apply
            
        Returns:
            pd.DataFrame: DataFrame with added rolling features
        """
        if column is None:
            column = self.target_col
            
        df = df.copy()
        
        for window in windows:
            for func in agg_funcs:
                if func == 'mean':
                    df[f'{column}_roll_{window}_{func}'] = df[column].rolling(window=window).mean()
                elif func == 'std':
                    df[f'{column}_roll_{window}_{func}'] = df[column].rolling(window=window).std()
                elif func == 'min':
                    df[f'{column}_roll_{window}_{func}'] = df[column].rolling(window=window).min()
                elif func == 'max':
                    df[f'{column}_roll_{window}_{func}'] = df[column].rolling(window=window).max()
                
        return df

def save_features(df: pd.DataFrame, output_path: str) -> None:
    """
    Save feature-engineered data to a CSV file.
    
    Args:
        df (pd.DataFrame): Feature-engineered DataFrame
        output_path (str): Path to save the features
    """
    import os
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)

def main():
    """Main function to demonstrate the module functionality."""
    print("Feature engineering module ready.")
    print("To use this module, import FeatureEngineer and call its methods.")
    print("Example usage:")
    print("  from features import FeatureEngineer")
    print("  fe = FeatureEngineer(date_col='date', target_col='sales')")
    print("  df_with_features = fe.create_date_features(your_dataframe)")
    print("  df_with_lags = fe.create_lag_features(df_with_features, lags=[1, 7, 14])")
    print("  df_with_rolling = fe.create_rolling_features(df_with_lags, windows=[7, 14])")

if __name__ == "__main__":
    main()
