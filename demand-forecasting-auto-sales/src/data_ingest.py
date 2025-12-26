"""
Data Ingestion Module

This module handles loading raw data from various sources and saving it in a standardized format.
"""
import os
import pandas as pd
from pathlib import Path

def load_data(file_path: str) -> pd.DataFrame:
    """
    Load data from a CSV file.
    
    Args:
        file_path (str): Path to the CSV file
        
    Returns:
        pd.DataFrame: Loaded data as a pandas DataFrame
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    
    return pd.read_csv(file_path)

def save_raw_data(df: pd.DataFrame, output_dir: str, filename: str) -> str:
    """
    Save raw data to a CSV file.
    
    Args:
        df (pd.DataFrame): Data to save
        output_dir (str): Directory to save the file
        filename (str): Name of the output file (without extension)
        
    Returns:
        str: Path to the saved file
    """
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{filename}.csv")
    df.to_csv(output_path, index=False)
    return output_path

def main():
    """Main function to demonstrate the module functionality."""
    # Example usage
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    raw_dir = os.path.join(data_dir, "raw")
    
    print("Data ingestion module ready.")
    print(f"Raw data directory: {os.path.abspath(raw_dir)}")
    print("Please place your input CSV files in the raw data directory.")

if __name__ == "__main__":
    main()
