"""
Evaluation Module

This module provides functions to evaluate forecast accuracy.
"""
import numpy as np
import pandas as pd
from typing import Dict, Tuple, List, Union
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
    r2_score
)

def calculate_metrics(
    y_true: Union[np.ndarray, pd.Series],
    y_pred: Union[np.ndarray, pd.Series],
    prefix: str = ''
) -> Dict[str, float]:
    """Calculate various forecast accuracy metrics.
    
    Args:
        y_true: Array-like of true values
        y_pred: Array-like of predicted values
        prefix: Optional prefix for metric names
        
    Returns:
        Dictionary containing the calculated metrics
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    
    # Filter out zeros to avoid division by zero in MAPE
    mask = y_true != 0
    if mask.sum() > 0:  # Only calculate MAPE if there are non-zero true values
        mape = mean_absolute_percentage_error(y_true[mask], y_pred[mask]) * 100
    else:
        mape = float('nan')
    
    metrics = {
        f"{prefix}MAE": mean_absolute_error(y_true, y_pred),
        f"{prefix}RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        f"{prefix}MAPE": mape,
        f"{prefix}R2": r2_score(y_true, y_pred)
    }
    
    return metrics

def calculate_forecast_errors(
    y_true: Union[np.ndarray, pd.Series],
    y_pred: Union[np.ndarray, pd.Series]
) -> Dict[str, np.ndarray]:
    """Calculate various error metrics for each forecast point.
    
    Args:
        y_true: Array-like of true values
        y_pred: Array-like of predicted values
        
    Returns:
        Dictionary containing error metrics for each point
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    
    errors = {
        'absolute_error': np.abs(y_true - y_pred),
        'squared_error': (y_true - y_pred) ** 2,
        'percentage_error': np.zeros_like(y_true, dtype=float)
    }
    
    # Calculate percentage error only where true value is not zero
    mask = y_true != 0
    errors['percentage_error'][mask] = (np.abs(y_true[mask] - y_pred[mask]) / y_true[mask]) * 100
    
    return errors

def evaluate_forecast(
    y_true: Union[np.ndarray, pd.Series],
    y_pred: Union[np.ndarray, pd.Series],
    model_name: str = 'model'
) -> Dict[str, float]:
    """Evaluate forecast accuracy and return comprehensive metrics.
    
    Args:
        y_true: Array-like of true values
        y_pred: Array-like of predicted values
        model_name: Name of the model for reporting
        
    Returns:
        Dictionary containing evaluation metrics
    """
    # Calculate overall metrics
    metrics = calculate_metrics(y_true, y_pred)
    
    # Calculate errors
    errors = calculate_forecast_errors(y_true, y_pred)
    
    # Add error statistics
    metrics.update({
        f"{model_name}_mean_absolute_error": np.mean(errors['absolute_error']),
        f"{model_name}_median_absolute_error": np.median(errors['absolute_error']),
        f"{model_name}_std_absolute_error": np.std(errors['absolute_error']),
        f"{model_name}_mean_percentage_error": np.mean(errors['percentage_error']),
        f"{model_name}_median_percentage_error": np.median(errors['percentage_error']),
        f"{model_name}_std_percentage_error": np.std(errors['percentage_error']),
    })
    
    return metrics

def compare_models(
    y_true: Union[np.ndarray, pd.Series],
    predictions: Dict[str, np.ndarray],
    baseline_model: str = None
) -> pd.DataFrame:
    """Compare multiple forecast models.
    
    Args:
        y_true: Array-like of true values
        predictions: Dictionary of model_name: y_pred pairs
        baseline_model: Name of the model to use as baseline for relative metrics
        
    Returns:
        DataFrame with comparison metrics
    """
    results = []
    
    # Evaluate each model
    for model_name, y_pred in predictions.items():
        metrics = evaluate_forecast(y_true, y_pred, model_name)
        metrics['model'] = model_name
        results.append(metrics)
    
    # Create results DataFrame
    df_results = pd.DataFrame(results)
    
    # Calculate relative metrics if baseline is provided
    if baseline_model and baseline_model in predictions:
        baseline_mae = df_results.loc[
            df_results['model'] == baseline_model, 'MAE'
        ].values[0]
        
        df_results['MAE_improvement'] = (
            (baseline_mae - df_results['MAE']) / baseline_mae * 100
        )
    
    # Reorder columns for better readability
    cols = ['model', 'MAE', 'RMSE', 'MAPE', 'R2']
    other_cols = [c for c in df_results.columns if c not in cols]
    df_results = df_results[cols + other_cols]
    
    return df_results

def calculate_confidence_intervals(
    y_true: Union[np.ndarray, pd.Series],
    y_pred: Union[np.ndarray, pd.Series],
    confidence: float = 0.95
) -> Dict[str, float]:
    """Calculate prediction intervals for the forecast.
    
    Args:
        y_true: Array-like of true values
        y_pred: Array-like of predicted values
        confidence: Confidence level (0-1)
        
    Returns:
        Dictionary with interval information
    """
    residuals = y_true - y_pred
    std_residual = np.std(residuals)
    z_score = 1.96  # For 95% confidence (approximate)
    
    return {
        'lower_bound': y_pred - z_score * std_residual,
        'upper_bound': y_pred + z_score * std_residual,
        'confidence_level': confidence
    }

def main():
    """Main function to demonstrate the module functionality."""
    print("Evaluation module ready.")
    print("Available functions:")
    print("- calculate_metrics(y_true, y_pred): Calculate MAE, RMSE, MAPE, and R2")
    print("- evaluate_forecast(y_true, y_pred, model_name): Comprehensive forecast evaluation")
    print("- compare_models(y_true, predictions, baseline_model): Compare multiple models")
    print("- calculate_confidence_intervals(y_true, y_pred, confidence): Calculate prediction intervals")
    
    print("\nExample usage:")
    print("  import numpy as np")
    print("  from evaluate import evaluate_forecast")
    print("  y_true = np.array([10, 20, 30, 40, 50])")
    print("  y_pred = np.array([12, 18, 28, 42, 48])")
    print("  metrics = evaluate_forecast(y_true, y_pred, 'test_model')")
    print("  print(metrics)")

if __name__ == "__main__":
    main()
