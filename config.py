"""
Global configuration for the Demand Forecasting Application.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ── API Keys ──────────────────────────────────────────────────────────────────
GROQ_API_KEY   = os.getenv("GROQ_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# ── App Meta ──────────────────────────────────────────────────────────────────
APP_TITLE       = "DemandIQ — Intelligent Forecasting Platform"
APP_VERSION     = "2.0.0"
APP_ICON        = "📈"

# ── Company Types ─────────────────────────────────────────────────────────────
COMPANY_TYPES = [
    "Retail / E-Commerce",
    "Automotive",
    "Healthcare / Pharma",
    "Manufacturing",
    "Food & Beverage",
    "Logistics / Supply Chain",
    "Technology / Electronics",
    "Energy & Utilities",
    "Financial Services",
    "Agriculture",
    "Fashion / Apparel",
    "Real Estate",
]

# ── Supported File Extensions ─────────────────────────────────────────────────
SUPPORTED_EXTENSIONS = [
    "csv", "xlsx", "xls", "json", "parquet",
    "xml", "txt", "tsv", "pdf",
]

# ── Forecasting Models ────────────────────────────────────────────────────────
CLASSICAL_MODELS = ["ARIMA", "SARIMA", "Exponential Smoothing (ETS)", "Holt-Winters"]
ML_MODELS        = ["XGBoost", "LightGBM", "Random Forest", "Ridge Regression"]
DL_MODELS        = ["LSTM (PyTorch)", "NeuralProphet"]
ALL_MODELS       = CLASSICAL_MODELS + ML_MODELS + DL_MODELS

# ── Forecast Horizons ─────────────────────────────────────────────────────────
FREQ_OPTIONS = {
    "Daily":    "D",
    "Weekly":   "W",
    "Monthly":  "M",
    "Quarterly":"Q",
}

# ── Metrics ───────────────────────────────────────────────────────────────────
METRIC_DESCRIPTIONS = {
    "MAE":   "Mean Absolute Error — average absolute difference between predicted and actual",
    "RMSE":  "Root Mean Squared Error — penalises large errors more than MAE",
    "MAPE":  "Mean Absolute Percentage Error — scale-independent percentage accuracy",
    "R2":    "R² Score — proportion of variance explained by the model (1 = perfect)",
}
