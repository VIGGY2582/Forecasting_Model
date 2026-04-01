"""
Forecasting engine — Classical, ML, Deep-Learning, and Prophet models.
Every model returns a unified dict:
{
    "model_name": str,
    "forecast":   pd.Series,   # future predictions
    "fitted":     pd.Series,   # in-sample fit on test set
    "metrics":    dict,        # MAE, RMSE, MAPE, R2
    "conf_int":   pd.DataFrame | None  # lower/upper CI
}
"""

import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")


# ─── metric helper ────────────────────────────────────────────────────────────

def compute_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    actual    = np.array(actual, dtype=float)
    predicted = np.array(predicted, dtype=float)
    mae  = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mask = actual != 0
    mape = np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100 if mask.any() else np.nan
    r2   = r2_score(actual, predicted) if len(actual) > 1 else np.nan
    return {"MAE": round(mae, 4), "RMSE": round(rmse, 4),
            "MAPE": round(mape, 4), "R2": round(r2, 4)}


# ─── Classical ───────────────────────────────────────────────────────────────

def run_arima(train: pd.Series, test: pd.Series, horizon: int, freq: str) -> dict:
    from statsmodels.tsa.arima.model import ARIMA
    import pmdarima as pm
    model = pm.auto_arima(train, seasonal=False, stepwise=True, suppress_warnings=True,
                          error_action="ignore", max_p=5, max_q=5)
    order = model.order
    fitted_model = ARIMA(train, order=order).fit()
    fitted_vals  = fitted_model.fittedvalues[-len(test):]
    fc_res       = fitted_model.forecast(steps=horizon)
    future_idx   = _future_index(train, horizon, freq)
    metrics = compute_metrics(test.values, fitted_vals.values)
    return {
        "model_name": f"ARIMA{order}",
        "forecast":   pd.Series(fc_res.values, index=future_idx),
        "fitted":     pd.Series(fitted_vals.values, index=test.index),
        "metrics":    metrics,
        "conf_int":   None,
    }


def run_sarima(train: pd.Series, test: pd.Series, horizon: int, freq: str) -> dict:
    import pmdarima as pm
    m = {"M": 12, "Q": 4, "W": 52, "D": 7}.get(freq, 1)
    model = pm.auto_arima(train, seasonal=True, m=m, stepwise=True,
                          suppress_warnings=True, error_action="ignore",
                          max_p=3, max_q=3, max_P=2, max_Q=2)
    order  = model.order
    sorder = model.seasonal_order
    preds, ci = model.predict(n_periods=len(test) + horizon, return_conf_int=True)
    fitted_vals = pd.Series(preds[:len(test)], index=test.index)
    future_idx  = _future_index(train, horizon, freq)
    fc          = pd.Series(preds[len(test):], index=future_idx)
    ci_df = pd.DataFrame(ci[len(test):], index=future_idx, columns=["lower", "upper"])
    metrics = compute_metrics(test.values, fitted_vals.values)
    return {
        "model_name": f"SARIMA{order}x{sorder}",
        "forecast":   fc,
        "fitted":     fitted_vals,
        "metrics":    metrics,
        "conf_int":   ci_df,
    }


def run_ets(train: pd.Series, test: pd.Series, horizon: int, freq: str) -> dict:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    seasonal_periods = {"M": 12, "Q": 4, "W": 52, "D": 7}.get(freq, 1)
    try:
        model = ExponentialSmoothing(
            train, trend="add", seasonal="add",
            seasonal_periods=seasonal_periods, initialization_method="estimated"
        ).fit(optimized=True)
    except Exception:
        model = ExponentialSmoothing(train, trend="add", initialization_method="estimated").fit()
    fitted_vals = model.fittedvalues[-len(test):]
    fc          = model.forecast(horizon)
    future_idx  = _future_index(train, horizon, freq)
    fc.index    = future_idx
    metrics = compute_metrics(test.values, fitted_vals.values)
    return {
        "model_name": "Exponential Smoothing (ETS)",
        "forecast":   fc,
        "fitted":     pd.Series(fitted_vals.values, index=test.index),
        "metrics":    metrics,
        "conf_int":   None,
    }


def run_holt_winters(train: pd.Series, test: pd.Series, horizon: int, freq: str) -> dict:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    seasonal_periods = {"M": 12, "Q": 4, "W": 52, "D": 7}.get(freq, 1)
    try:
        model = ExponentialSmoothing(
            train, trend="mul", seasonal="mul",
            seasonal_periods=seasonal_periods, initialization_method="estimated"
        ).fit()
    except Exception:
        model = ExponentialSmoothing(train, trend="add", initialization_method="estimated").fit()
    fitted_vals = model.fittedvalues[-len(test):]
    fc          = model.forecast(horizon)
    future_idx  = _future_index(train, horizon, freq)
    fc.index    = future_idx
    metrics = compute_metrics(test.values, fitted_vals.values)
    return {
        "model_name": "Holt-Winters",
        "forecast":   fc,
        "fitted":     pd.Series(fitted_vals.values, index=test.index),
        "metrics":    metrics,
        "conf_int":   None,
    }


# ─── ML Models ────────────────────────────────────────────────────────────────

def _ml_features(ts: pd.Series, lags: int = 12) -> pd.DataFrame:
    df = pd.DataFrame({"y": ts})
    df.index = pd.to_datetime(df.index)
    df["month"]   = df.index.month
    df["quarter"] = df.index.quarter
    df["year"]    = df.index.year
    df["t"]       = np.arange(len(df))
    df["sin_m"]   = np.sin(2 * np.pi * df.index.month / 12)
    df["cos_m"]   = np.cos(2 * np.pi * df.index.month / 12)
    for lag in range(1, lags + 1):
        df[f"lag_{lag}"] = df["y"].shift(lag)
    for w in [3, 6, 12]:
        df[f"rm_{w}"] = df["y"].shift(1).rolling(w).mean()
        df[f"rs_{w}"] = df["y"].shift(1).rolling(w).std()
    return df.dropna()


def _run_ml_model(model_obj, model_name, train, test, horizon, freq):
    full = pd.concat([train, test])
    df   = _ml_features(full)
    feat_cols = [c for c in df.columns if c != "y"]

    X_tr = df.loc[train.index.intersection(df.index), feat_cols]
    y_tr = df.loc[train.index.intersection(df.index), "y"]
    X_te = df.loc[test.index.intersection(df.index), feat_cols]
    y_te = df.loc[test.index.intersection(df.index), "y"]

    model_obj.fit(X_tr, y_tr)
    y_pred = model_obj.predict(X_te)
    metrics = compute_metrics(y_te.values, y_pred)

    # Recursive forecasting
    history = full.copy()
    future_preds = []
    future_idx   = _future_index(train, horizon, freq)
    for fi in future_idx:
        ext  = pd.concat([history, pd.Series([np.nan], index=[fi])])
        feat = _ml_features(ext)
        if fi in feat.index:
            row  = feat.loc[[fi], feat_cols]
            pred = model_obj.predict(row)[0]
        else:
            pred = history.iloc[-1]
        future_preds.append(pred)
        history = pd.concat([history, pd.Series([pred], index=[fi])])

    return {
        "model_name": model_name,
        "forecast":   pd.Series(future_preds, index=future_idx),
        "fitted":     pd.Series(y_pred, index=y_te.index),
        "metrics":    metrics,
        "conf_int":   None,
    }


def run_xgboost(train, test, horizon, freq):
    from xgboost import XGBRegressor
    m = XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=4,
                     subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0)
    return _run_ml_model(m, "XGBoost", train, test, horizon, freq)


def run_lightgbm(train, test, horizon, freq):
    from lightgbm import LGBMRegressor
    m = LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31,
                      random_state=42, verbose=-1)
    return _run_ml_model(m, "LightGBM", train, test, horizon, freq)


def run_random_forest(train, test, horizon, freq):
    from sklearn.ensemble import RandomForestRegressor
    m = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1)
    return _run_ml_model(m, "Random Forest", train, test, horizon, freq)


def run_ridge(train, test, horizon, freq):
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    m = Pipeline([("sc", StandardScaler()), ("ridge", Ridge(alpha=1.0))])
    return _run_ml_model(m, "Ridge Regression", train, test, horizon, freq)


# ─── Prophet ─────────────────────────────────────────────────────────────────

def run_prophet(train: pd.Series, test: pd.Series, horizon: int, freq: str) -> dict:
    """NeuralProphet-based forecasting (no cmdstan required)."""
    try:
        from neuralprophet import NeuralProphet
        import logging
        logging.getLogger("NP.utils").setLevel(logging.ERROR)
        logging.getLogger("NP.forecaster").setLevel(logging.ERROR)

        freq_map = {"D": "D", "W": "W", "M": "MS", "Q": "QS"}
        pf = freq_map.get(freq, "MS")

        df_all = pd.DataFrame({
            "ds": pd.concat([train, test]).index,
            "y":  pd.concat([train, test]).values,
        })
        df_train = pd.DataFrame({"ds": train.index, "y": train.values})

        n_lags = min(6, max(1, len(train) // 4))
        m = NeuralProphet(
            yearly_seasonality=True,
            weekly_seasonality=(freq in ["D", "W"]),
            daily_seasonality=False,
            n_lags=n_lags,
            n_forecasts=1,
            epochs=60,
            batch_size=16,
            learning_rate=0.01,
            trainer_config={"accelerator": "cpu"},
        )
        m.fit(df_train, freq=pf, progress=False)

        # Fitted on test
        df_test_full = pd.DataFrame({"ds": pd.concat([train, test]).index,
                                     "y":  pd.concat([train, test]).values})
        future_df = m.make_future_dataframe(df_test_full, periods=horizon, n_historic_predictions=len(test))
        forecast  = m.predict(future_df)

        fitted_col = [c for c in forecast.columns if c.startswith("yhat") and len(c) <= 6]
        yhat_col   = fitted_col[0] if fitted_col else "yhat1"

        fitted_rows = forecast[forecast["ds"].isin(test.index)].set_index("ds")
        fitted_vals = fitted_rows[yhat_col] if yhat_col in fitted_rows.columns else pd.Series(
            [train.mean()] * len(test), index=test.index)

        future_rows = forecast[~forecast["ds"].isin(pd.concat([train, test]).index)].set_index("ds")
        if len(future_rows) < horizon:
            future_idx = _future_index(train, horizon, freq)
            fc_vals = pd.Series([fitted_vals.mean()] * horizon, index=future_idx)
        else:
            fc_vals = future_rows[yhat_col].iloc[:horizon]

        metrics = compute_metrics(test.values, fitted_vals.values[:len(test)])
        return {
            "model_name": "NeuralProphet",
            "forecast":   fc_vals,
            "fitted":     fitted_vals,
            "metrics":    metrics,
            "conf_int":   None,
        }
    except Exception as e:
        # Graceful fallback to ETS if neuralprophet fails
        print(f"NeuralProphet failed ({e}), falling back to ETS.")
        return run_ets(train, test, horizon, freq)


# ─── LSTM ─────────────────────────────────────────────────────────────────────

def run_lstm(train: pd.Series, test: pd.Series, horizon: int, freq: str) -> dict:
    import torch
    import torch.nn as nn
    from sklearn.preprocessing import MinMaxScaler

    SEQ_LEN = min(12, len(train) // 3)
    scaler  = MinMaxScaler()
    train_s = scaler.fit_transform(train.values.reshape(-1, 1))
    test_s  = scaler.transform(test.values.reshape(-1, 1))
    all_s   = np.concatenate([train_s, test_s], axis=0)

    def make_sequences(data, seq_len):
        X, y = [], []
        for i in range(len(data) - seq_len):
            X.append(data[i:i + seq_len])
            y.append(data[i + seq_len])
        return np.array(X), np.array(y)

    X_all, y_all = make_sequences(train_s, SEQ_LEN)
    X_t  = torch.tensor(X_all, dtype=torch.float32)
    y_t  = torch.tensor(y_all, dtype=torch.float32)

    class LSTMNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(1, 64, num_layers=2, batch_first=True, dropout=0.2)
            self.fc = nn.Linear(64, 1)
        def forward(self, x):
            out, _ = self.lstm(x)
            return self.fc(out[:, -1, :])

    net  = LSTMNet()
    opt  = torch.optim.Adam(net.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    net.train()
    for epoch in range(80):
        opt.zero_grad()
        pred = net(X_t)
        loss = loss_fn(pred, y_t)
        loss.backward()
        opt.step()

    net.eval()
    with torch.no_grad():
        # fitted on test
        fitted_preds = []
        for i in range(len(test)):
            start = len(train_s) - SEQ_LEN + i
            seq   = all_s[start:start + SEQ_LEN]
            inp   = torch.tensor(seq, dtype=torch.float32).unsqueeze(0)
            fitted_preds.append(net(inp).item())

        # future
        context = all_s[-SEQ_LEN:].tolist()
        future_preds_s = []
        for _ in range(horizon):
            seq  = torch.tensor(context[-SEQ_LEN:], dtype=torch.float32).unsqueeze(0)
            pred = net(seq).item()
            future_preds_s.append(pred)
            context.append([[pred]])

    fitted_vals  = scaler.inverse_transform(np.array(fitted_preds).reshape(-1, 1)).flatten()
    future_vals  = scaler.inverse_transform(np.array(future_preds_s).reshape(-1, 1)).flatten()
    future_idx   = _future_index(train, horizon, freq)
    metrics = compute_metrics(test.values, fitted_vals)
    return {
        "model_name": "LSTM (PyTorch)",
        "forecast":   pd.Series(future_vals, index=future_idx),
        "fitted":     pd.Series(fitted_vals, index=test.index),
        "metrics":    metrics,
        "conf_int":   None,
    }


# ─── dispatcher ───────────────────────────────────────────────────────────────

MODEL_RUNNERS = {
    "ARIMA":                       run_arima,
    "SARIMA":                      run_sarima,
    "Exponential Smoothing (ETS)": run_ets,
    "Holt-Winters":                run_holt_winters,
    "XGBoost":                     run_xgboost,
    "LightGBM":                    run_lightgbm,
    "Random Forest":               run_random_forest,
    "Ridge Regression":            run_ridge,
    "NeuralProphet":               run_prophet,
    "LSTM (PyTorch)":              run_lstm,
}


def run_model(model_name: str, train: pd.Series, test: pd.Series,
              horizon: int, freq: str) -> dict:
    runner = MODEL_RUNNERS.get(model_name)
    if runner is None:
        raise ValueError(f"Unknown model: {model_name}")
    return runner(train, test, horizon, freq)


# ─── utility ──────────────────────────────────────────────────────────────────

def _future_index(train: pd.Series, horizon: int, freq: str) -> pd.DatetimeIndex:
    last = train.index[-1]
    freq_map = {"M": "MS", "Q": "QS", "W": "W", "D": "D"}
    f = freq_map.get(freq, freq)
    try:
        return pd.date_range(start=last, periods=horizon + 1, freq=f)[1:]
    except Exception:
        return pd.date_range(start=last, periods=horizon + 1, freq="MS")[1:]


def compare_models(results: list) -> pd.DataFrame:
    rows = []
    for r in results:
        row = {"Model": r["model_name"]}
        row.update(r["metrics"])
        rows.append(row)
    df = pd.DataFrame(rows).set_index("Model")
    return df.sort_values("RMSE")
