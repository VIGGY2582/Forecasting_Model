"""
Preprocessing & Feature Engineering pipeline.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder


# ─── core pipeline ────────────────────────────────────────────────────────────

def detect_target_and_date(df: pd.DataFrame):
    """Heuristically detect the most likely date column and target (demand) column."""
    date_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
    num_cols  = df.select_dtypes(include=np.number).columns.tolist()

    date_col = date_cols[0] if date_cols else None

    demand_keywords = ["demand", "sales", "quantity", "qty", "units", "volume",
                       "revenue", "orders", "amount", "count", "sold", "total"]
    target_col = None
    for kw in demand_keywords:
        for col in num_cols:
            if kw in col.lower():
                target_col = col
                break
        if target_col:
            break
    if not target_col and num_cols:
        target_col = num_cols[-1]

    return date_col, target_col


def prepare_time_series(df: pd.DataFrame, date_col: str, target_col: str,
                        freq: str = "M", agg: str = "sum") -> pd.DataFrame:
    """
    Resample the DataFrame to the chosen frequency, aggregate target column,
    and return a clean time-indexed Series-like DataFrame.
    """
    ts = df[[date_col, target_col]].copy()
    ts[date_col] = pd.to_datetime(ts[date_col], errors="coerce")
    ts = ts.dropna(subset=[date_col])
    ts[target_col] = pd.to_numeric(ts[target_col], errors="coerce").fillna(0)
    ts = ts.set_index(date_col).sort_index()

    agg_func = {"sum": "sum", "mean": "mean", "median": "median"}.get(agg, "sum")
    ts = ts.resample(freq).agg(agg_func)
    ts = ts.ffill().fillna(0)
    return ts


def add_time_features(df: pd.DataFrame, date_col: str = None) -> pd.DataFrame:
    """Add calendar-based features for ML models."""
    out = df.copy()
    idx = out.index if date_col is None else pd.to_datetime(out[date_col])

    if hasattr(idx, "month"):
        out["month"]      = idx.month
        out["quarter"]    = idx.quarter
        out["year"]       = idx.year
        out["week"]       = idx.isocalendar().week.astype(int) if hasattr(idx, "isocalendar") else idx.week
        out["dayofweek"]  = idx.dayofweek
        out["dayofyear"]  = idx.dayofyear
        out["is_month_start"] = idx.is_month_start.astype(int)
        out["is_month_end"]   = idx.is_month_end.astype(int)
        out["sin_month"]  = np.sin(2 * np.pi * idx.month / 12)
        out["cos_month"]  = np.cos(2 * np.pi * idx.month / 12)
    return out


def add_lag_features(df: pd.DataFrame, target_col: str,
                     lags: list = [1, 2, 3, 6, 12]) -> pd.DataFrame:
    out = df.copy()
    for lag in lags:
        out[f"lag_{lag}"] = out[target_col].shift(lag)
    return out


def add_rolling_features(df: pd.DataFrame, target_col: str,
                         windows: list = [3, 6, 12]) -> pd.DataFrame:
    out = df.copy()
    for w in windows:
        out[f"rolling_mean_{w}"] = out[target_col].shift(1).rolling(w).mean()
        out[f"rolling_std_{w}"]  = out[target_col].shift(1).rolling(w).std()
    return out


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    cat_cols = out.select_dtypes(include="object").columns.tolist()
    for col in cat_cols:
        le = LabelEncoder()
        out[col] = le.fit_transform(out[col].astype(str))
    return out


def get_train_test_split(ts: pd.DataFrame, target_col: str, test_ratio: float = 0.20):
    n_test = max(1, int(len(ts) * test_ratio))
    train = ts.iloc[:-n_test]
    test  = ts.iloc[-n_test:]
    return train, test


def full_ml_pipeline(ts: pd.DataFrame, target_col: str) -> pd.DataFrame:
    """Build a fully-featured ML-ready DataFrame from a time-indexed series."""
    df = ts.copy()
    df = add_time_features(df)
    df = add_lag_features(df, target_col)
    df = add_rolling_features(df, target_col)
    df = encode_categoricals(df)
    df = df.dropna()
    return df


def describe_dataset(df: pd.DataFrame) -> dict:
    """Return rich descriptive statistics."""
    num = df.select_dtypes(include=np.number)
    return {
        "shape":       df.shape,
        "describe":    num.describe(),
        "skewness":    num.skew().to_dict(),
        "kurtosis":    num.kurtosis().to_dict(),
        "null_pct":    (df.isnull().mean() * 100).round(2).to_dict(),
        "corr":        num.corr(),
    }
