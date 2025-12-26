"""
Model Training Script

This script trains and evaluates baseline forecasting models on the automobile sales data.
"""
import os
import sys
import json
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

# Add the parent directory to the path to import our modules
sys.path.append(str(Path(__file__).parent.parent))
from src.models import ExponentialSmoothingModel, XGBoostModel, LGBMModel, evaluate_model, save_model
from src.features import FeatureEngineer
from src.visualize import plot_forecast, plot_residuals, save_plot

# Set up paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / 'data'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'
MODELS_DIR = BASE_DIR / 'models'
REPORTS_DIR = BASE_DIR / 'reports'
FIGURES_DIR = REPORTS_DIR / 'figures'

# Create necessary directories
for directory in [MODELS_DIR, FIGURES_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

def load_processed_data() -> pd.DataFrame:
    """Load the processed data."""
    processed_files = list(PROCESSED_DATA_DIR.glob('*.csv'))
    
    if not processed_files:
        raise FileNotFoundError(
            f"No processed data found in {PROCESSED_DATA_DIR}. "
            "Please run explore.py first to process the data."
        )
    
    # Load the first processed file
    file_path = processed_files[0]
    print(f"Loading processed data from {file_path}...")
    df = pd.read_csv(file_path, parse_dates=['date'])
    
    return df

def prepare_features(df: pd.DataFrame) -> tuple:
    """Prepare features for modeling."""
    print("Preparing features...")
    
    # Create date features
    fe = FeatureEngineer(date_col='date', target_col='sales')
    df = fe.create_date_features(df)
    
    # Create lag features
    df = fe.create_lag_features(df, lags=[1, 7, 14, 30])
    
    # Create rolling features
    df = fe.create_rolling_features(df, windows=[7, 14, 30], agg_funcs=['mean', 'std'])
    
    # Drop rows with NaN values (from lag/rolling features)
    df = df.dropna()
    
    # Split into features and target
    X = df.drop(columns=['date', 'sales'])
    y = df['sales']
    
    # Convert date to numeric for models that need it
    if 'date' in X.columns:
        X['date'] = pd.to_numeric(X['date'])
    
    return X, y, df

def train_test_split_time_series(
    X: pd.DataFrame, 
    y: pd.Series, 
    test_size: float = 0.2
) -> tuple:
    """Split the data into training and test sets, preserving time order."""
    split_idx = int(len(X) * (1 - test_size))
    
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    print(f"Training set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")
    
    return X_train, X_test, y_train, y_test

def train_and_evaluate_models(
    X_train: pd.DataFrame, 
    X_test: pd.DataFrame, 
    y_train: pd.Series, 
    y_test: pd.Series,
    df: pd.DataFrame
) -> dict:
    """Train and evaluate multiple forecasting models."""
    results = {}
    models = {
        'exponential_smoothing': ExponentialSmoothingModel(),
        'xgboost': XGBoostModel(),
        'lightgbm': LGBMModel()
    }
    
    # Train and evaluate each model
    for model_name, model in models.items():
        print(f"\nTraining {model_name}...")
        
        try:
            # Special handling for exponential smoothing (univariate)
            if model_name == 'exponential_smoothing':
                model.train(y_train)
                y_pred = model.predict(len(X_test))
            else:
                model.train(X_train, y_train)
                y_pred = model.predict(X_test)
            
            # Save the trained model
            model_path = MODELS_DIR / f"{model_name}_model.joblib"
            save_model(model, str(model_path))
            print(f"Saved {model_name} to {model_path}")
            
            # Evaluate the model
            metrics = evaluate_model(y_test, y_pred)
            results[model_name] = metrics
            
            # Plot actual vs predicted
            plot_results(
                df, 
                y_test, 
                y_pred, 
                model_name,
                metrics
            )
            
            # Print metrics
            print(f"\n{model_name.upper()} Metrics:")
            for metric, value in metrics.items():
                print(f"{metric}: {value:.4f}")
                
        except Exception as e:
            print(f"Error training {model_name}: {str(e)}")
    
    return results

def plot_results(
    df: pd.DataFrame,
    y_test: pd.Series,
    y_pred: np.ndarray,
    model_name: str,
    metrics: dict
) -> None:
    """Plot the model's predictions and save the figure."""
    # Create a DataFrame for plotting
    plot_df = df.iloc[-len(y_test):].copy()
    plot_df['predicted'] = y_pred
    
    # Create the plot
    plt.figure(figsize=(14, 7))
    
    # Plot actual values
    plt.plot(plot_df['date'], plot_df['sales'], 'b-', label='Actual')
    
    # Plot predicted values
    plt.plot(plot_df['date'], plot_df['predicted'], 'r--', label='Predicted')
    
    # Add title and labels
    plt.title(f'{model_name.upper()} - Actual vs Predicted Sales')
    plt.xlabel('Date')
    plt.ylabel('Number of Units Sold')
    plt.legend()
    
    # Add metrics to the plot
    metrics_text = '\n'.join([f'{k}: {v:.4f}' for k, v in metrics.items()])
    plt.figtext(0.15, 0.7, metrics_text, bbox=dict(facecolor='white', alpha=0.5))
    
    # Rotate x-axis labels
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    # Save the plot
    plot_path = FIGURES_DIR / f"{model_name}_predictions.png"
    plt.savefig(plot_path, bbox_inches='tight', dpi=300)
    plt.close()
    print(f"Saved prediction plot to {plot_path}")

def save_results(results: dict) -> None:
    """Save the model evaluation results to a JSON file."""
    # Convert numpy types to native Python types for JSON serialization
    def convert_types(obj):
        if isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_types(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_types(item) for item in obj]
        else:
            return obj
    
    # Save the results
    results_path = REPORTS_DIR / 'model_results.json'
    with open(results_path, 'w') as f:
        json.dump(convert_types(results), f, indent=2)
    
    print(f"\nSaved model results to {results_path}")

def main():
    """Main function to run the model training and evaluation."""
    print("=" * 50)
    print("Automobile Sales Forecasting - Model Training")
    print("=" * 50)
    
    try:
        # Load and prepare the data
        df = load_processed_data()
        X, y, df = prepare_features(df)
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split_time_series(X, y)
        
        # Train and evaluate models
        print("\nTraining and evaluating models...")
        results = train_and_evaluate_models(X_train, X_test, y_train, y_test, df)
        
        # Save the results
        save_results(results)
        
        # Print the best model
        if results:
            best_model = min(
                results.items(), 
                key=lambda x: x[1].get('MAE', float('inf'))
            )
            print(f"\nBest model based on MAE: {best_model[0]} (MAE: {best_model[1]['MAE']:.4f})")
        
        print("\nTraining complete!")
        print(f"Check the following directories for outputs:")
        print(f"- Models: {MODELS_DIR}")
        print(f"- Visualizations: {FIGURES_DIR}")
        print(f"- Results: {REPORTS_DIR}")
        
    except Exception as e:
        print(f"\nError: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
