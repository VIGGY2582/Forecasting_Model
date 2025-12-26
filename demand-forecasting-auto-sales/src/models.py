"""
Models Module

This module contains the implementation of various forecasting models.
"""
import os
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, Optional, Union
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from xgboost import XGBRegressor
import lightgbm as lgb

class BaseModel:
    """Base class for all forecasting models."""
    
    def __init__(self, model_name: str):
        """Initialize the base model."""
        self.model_name = model_name
        self.model = None
        self.is_fitted = False
    
    def train(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Train the model.
        
        Args:
            X: Features
            y: Target variable
        """
        raise NotImplementedError("Subclasses must implement this method.")
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions.
        
        Args:
            X: Features for prediction
            
        Returns:
            np.ndarray: Predicted values
        """
        if not self.is_fitted:
            raise RuntimeError("Model has not been trained yet.")
        return self.model.predict(X)
    
    def save(self, path: str) -> None:
        """Save the model to disk.
        
        Args:
            path: Path to save the model
        """
        if not self.is_fitted:
            raise RuntimeError("Model has not been trained yet.")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.model, path)
    
    def load(self, path: str) -> None:
        """Load a model from disk.
        
        Args:
            path: Path to the saved model
        """
        self.model = joblib.load(path)
        self.is_fitted = True

class ExponentialSmoothingModel(BaseModel):
    """Exponential Smoothing model for time series forecasting."""
    
    def __init__(self, trend='add', seasonal='add', seasonal_periods=12):
        """Initialize the Exponential Smoothing model."""
        super().__init__("exponential_smoothing")
        self.trend = trend
        self.seasonal = seasonal
        self.seasonal_periods = seasonal_periods
    
    def train(self, y: pd.Series, **kwargs) -> None:
        """Train the model.
        
        Args:
            y: Time series data
            **kwargs: Additional arguments for the model
        """
        self.model = ExponentialSmoothing(
            y,
            trend=self.trend,
            seasonal=self.seasonal,
            seasonal_periods=self.seasonal_periods,
            **kwargs
        ).fit()
        self.is_fitted = True
    
    def predict(self, steps: int) -> np.ndarray:
        """Make predictions.
        
        Args:
            steps: Number of steps to forecast
            
        Returns:
            np.ndarray: Predicted values
        """
        if not self.is_fitted:
            raise RuntimeError("Model has not been trained yet.")
        return self.model.forecast(steps)

class XGBoostModel(BaseModel):
    """XGBoost model for time series forecasting."""
    
    def __init__(self, **kwargs):
        """Initialize the XGBoost model."""
        super().__init__("xgboost")
        self.model = XGBRegressor(
            objective='reg:squarederror',
            n_estimators=100,
            random_state=42,
            **kwargs
        )
    
    def train(self, X: pd.DataFrame, y: pd.Series, **kwargs) -> None:
        """Train the model.
        
        Args:
            X: Features
            y: Target variable
            **kwargs: Additional arguments for the fit method
        """
        self.model.fit(X, y, **kwargs)
        self.is_fitted = True

class LGBMModel(BaseModel):
    """LightGBM model for time series forecasting."""
    
    def __init__(self, **kwargs):
        """Initialize the LightGBM model."""
        super().__init__("lightgbm")
        self.model = lgb.LGBMRegressor(
            objective='regression',
            n_estimators=100,
            random_state=42,
            **kwargs
        )
    
    def train(self, X: pd.DataFrame, y: pd.Series, **kwargs) -> None:
        """Train the model.
        
        Args:
            X: Features
            y: Target variable
            **kwargs: Additional arguments for the fit method
        """
        self.model.fit(X, y, **kwargs)
        self.is_fitted = True

def evaluate_model(
    y_true: np.ndarray, 
    y_pred: np.ndarray
) -> Dict[str, float]:
    """Calculate evaluation metrics.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        
    Returns:
        Dict[str, float]: Dictionary of metrics
    """
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    
    return {
        'MAE': mae,
        'RMSE': rmse,
        'MAPE': mape
    }

def time_series_cv(
    model: BaseModel, 
    X: pd.DataFrame, 
    y: pd.Series, 
    n_splits: int = 5,
    **kwargs
) -> Dict[str, float]:
    """Perform time series cross-validation.
    
    Args:
        model: Model to evaluate
        X: Features
        y: Target variable
        n_splits: Number of splits for cross-validation
        **kwargs: Additional arguments for the model's train method
        
    Returns:
        Dict[str, float]: Average metrics across all folds
    """
    tscv = TimeSeriesSplit(n_splits=n_splits)
    metrics = {'MAE': [], 'RMSE': [], 'MAPE': []}
    
    for train_index, test_index in tscv.split(X):
        X_train, X_test = X.iloc[train_index], X.iloc[test_index]
        y_train, y_test = y.iloc[train_index], y.iloc[test_index]
        
        # Train model
        model.train(X_train, y_train, **kwargs)
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        fold_metrics = evaluate_model(y_test, y_pred)
        
        # Store metrics
        for metric in metrics:
            metrics[metric].append(fold_metrics[metric])
    
    # Calculate average metrics
    avg_metrics = {metric: np.mean(values) for metric, values in metrics.items()}
    
    return avg_metrics

def save_model(model: BaseModel, path: str) -> None:
    """Save a trained model to disk.
    
    Args:
        model: Trained model
        path: Path to save the model
    """
    model.save(path)

def load_model(model_class: type, path: str) -> BaseModel:
    """Load a saved model from disk.
    
    Args:
        model_class: Model class
        path: Path to the saved model
        
    Returns:
        BaseModel: Loaded model instance
    """
    model = model_class()
    model.load(path)
    return model

def main():
    """Main function to demonstrate the module functionality."""
    print("Models module ready.")
    print("Available models:")
    print("- ExponentialSmoothingModel: For univariate time series forecasting")
    print("- XGBoostModel: Gradient boosting model for time series forecasting")
    print("- LGBMModel: LightGBM model for time series forecasting")
    print("\nExample usage:")
    print("  from models import XGBoostModel, evaluate_model")
    print("  model = XGBoostModel()")
    print("  model.train(X_train, y_train)")
    print("  y_pred = model.predict(X_test)")
    print("  metrics = evaluate_model(y_test, y_pred)")
    print("  model.save('models/xgboost_model.joblib')")

if __name__ == "__main__":
    main()
