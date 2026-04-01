"""
Visualization helpers — all Plotly-based, premium dark-theme charts.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

PALETTE = ["#6C63FF", "#FF6584", "#43E97B", "#F7971E", "#4FACFE",
           "#FA709A", "#FEE140", "#A18CD1", "#FBC2EB", "#84FAB0"]

DARK_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(15,17,26,0)",
    plot_bgcolor="rgba(15,17,26,0)",
    font=dict(family="Inter, sans-serif", color="#E2E8F0"),
    margin=dict(l=20, r=20, t=50, b=20),
    legend=dict(bgcolor="rgba(255,255,255,0.05)", bordercolor="rgba(255,255,255,0.1)", borderwidth=1),
)


# ─── Time Series Overview ─────────────────────────────────────────────────────

def plot_time_series(ts: pd.Series, title: str = "Historical Demand", color: str = PALETTE[0]) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=ts.index, y=ts.values,
        mode="lines+markers",
        line=dict(color=color, width=2.5),
        marker=dict(size=4, color=color, opacity=0.8),
        fill="tozeroy",
        fillcolor=f"rgba(108,99,255,0.08)",
        name="Demand",
        hovertemplate="<b>%{x|%b %Y}</b><br>Demand: %{y:,.2f}<extra></extra>",
    ))
    fig.update_layout(**DARK_LAYOUT, title=dict(text=title, font=dict(size=20, color="#A78BFA")))
    fig.update_xaxes(showgrid=True, gridcolor="rgba(255,255,255,0.05)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(255,255,255,0.05)")
    return fig


# ─── Forecast Chart ───────────────────────────────────────────────────────────

def plot_forecast(train: pd.Series, test: pd.Series, results: list, title: str = "Forecast Results") -> go.Figure:
    fig = go.Figure()
    # Historical
    fig.add_trace(go.Scatter(
        x=train.index, y=train.values,
        mode="lines", name="Train",
        line=dict(color="#94A3B8", width=2),
        hovertemplate="<b>%{x|%b %Y}</b><br>Train: %{y:,.2f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=test.index, y=test.values,
        mode="lines+markers", name="Actual (Test)",
        line=dict(color="#43E97B", width=2.5, dash="dot"),
        marker=dict(size=5),
        hovertemplate="<b>%{x|%b %Y}</b><br>Actual: %{y:,.2f}<extra></extra>",
    ))
    # Each model forecast
    for i, res in enumerate(results):
        clr = PALETTE[i % len(PALETTE)]
        fig.add_trace(go.Scatter(
            x=res["forecast"].index, y=res["forecast"].values,
            mode="lines+markers", name=f"{res['model_name']} Forecast",
            line=dict(color=clr, width=2.5),
            marker=dict(size=5),
            hovertemplate=f"<b>%{{x|%b %Y}}</b><br>{res['model_name']}: %{{y:,.2f}}<extra></extra>",
        ))
        if res.get("conf_int") is not None:
            ci = res["conf_int"]
            fig.add_trace(go.Scatter(
                x=list(ci.index) + list(ci.index[::-1]),
                y=list(ci["upper"]) + list(ci["lower"][::-1]),
                fill="toself", fillcolor=f"rgba({_hex_to_rgb(clr)},0.12)",
                line=dict(color="rgba(255,255,255,0)"),
                showlegend=False, name=f"{res['model_name']} CI",
                hoverinfo="skip",
            ))
    fig.update_layout(**DARK_LAYOUT, title=dict(text=title, font=dict(size=20, color="#A78BFA")))
    fig.update_xaxes(showgrid=True, gridcolor="rgba(255,255,255,0.05)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(255,255,255,0.05)")
    # Shade forecast region
    if results:
        fc_start = results[0]["forecast"].index[0]
        fig.add_vrect(x0=fc_start, x1=results[0]["forecast"].index[-1],
                      fillcolor="rgba(108,99,255,0.06)", layer="below",
                      line_width=0, annotation_text="Forecast Zone",
                      annotation_position="top left",
                      annotation_font=dict(color="#A78BFA", size=11))
    return fig


# ─── Metrics comparison bar chart ─────────────────────────────────────────────

def plot_metrics_comparison(metrics_df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(rows=1, cols=4, subplot_titles=["MAE", "RMSE", "MAPE (%)", "R²"])
    cols_metrics = ["MAE", "RMSE", "MAPE", "R2"]
    for j, metric in enumerate(cols_metrics, start=1):
        if metric not in metrics_df.columns:
            continue
        vals = metrics_df[metric]
        colors = [PALETTE[i % len(PALETTE)] for i in range(len(vals))]
        fig.add_trace(
            go.Bar(x=metrics_df.index.tolist(), y=vals, name=metric,
                   marker_color=colors, showlegend=False,
                   text=[f"{v:.3f}" for v in vals], textposition="outside"),
            row=1, col=j,
        )
    fig.update_layout(**DARK_LAYOUT, title=dict(text="Model Performance Comparison",
                                                font=dict(size=20, color="#A78BFA")),
                      height=380)
    return fig


# ─── EDA charts ───────────────────────────────────────────────────────────────

def plot_distribution(series: pd.Series, col_name: str) -> go.Figure:
    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=[f"{col_name} - Distribution", f"{col_name} - Box Plot"])
    fig.add_trace(go.Histogram(x=series.dropna(), nbinsx=40,
                               marker_color=PALETTE[0], opacity=0.85, name="Histogram"), row=1, col=1)
    fig.add_trace(go.Box(y=series.dropna(), marker_color=PALETTE[1],
                         boxmean="sd", name="Box"), row=1, col=2)
    fig.update_layout(**DARK_LAYOUT, title=dict(text=f"Distribution Analysis: {col_name}",
                                                font=dict(size=18, color="#A78BFA")), height=380)
    return fig


def plot_correlation_heatmap(corr: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Heatmap(
        z=corr.values, x=corr.columns.tolist(), y=corr.index.tolist(),
        colorscale="RdBu", zmid=0, zmin=-1, zmax=1,
        text=corr.round(2).values, texttemplate="%{text}",
        colorbar=dict(title="Correlation"),
    ))
    fig.update_layout(**DARK_LAYOUT,
                      title=dict(text="Feature Correlation Matrix", font=dict(size=18, color="#A78BFA")),
                      height=480)
    return fig


def plot_seasonal_decomposition(ts: pd.Series, freq: str = "M") -> go.Figure:
    from statsmodels.tsa.seasonal import seasonal_decompose
    period = {"M": 12, "Q": 4, "W": 52, "D": 7}.get(freq, 12)
    if len(ts) < 2 * period:
        fig = go.Figure()
        fig.add_annotation(text="Not enough data for seasonal decomposition.",
                           showarrow=False, font=dict(size=16))
        fig.update_layout(**DARK_LAYOUT)
        return fig
    result = seasonal_decompose(ts, model="additive", period=period, extrapolate_trend="freq")
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True,
                        subplot_titles=["Observed", "Trend", "Seasonal", "Residual"])
    components = [result.observed, result.trend, result.seasonal, result.resid]
    for i, (comp, clr) in enumerate(zip(components, PALETTE[:4]), start=1):
        fig.add_trace(go.Scatter(x=comp.index, y=comp.values,
                                 mode="lines", line=dict(color=clr, width=2),
                                 showlegend=False), row=i, col=1)
    fig.update_layout(**DARK_LAYOUT,
                      title=dict(text="Seasonal Decomposition", font=dict(size=18, color="#A78BFA")),
                      height=600)
    return fig


def plot_rolling_stats(ts: pd.Series, window: int = 3) -> go.Figure:
    rolling_mean = ts.rolling(window).mean()
    rolling_std  = ts.rolling(window).std()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ts.index, y=ts, mode="lines", name="Original",
                             line=dict(color=PALETTE[0], width=1.5)))
    fig.add_trace(go.Scatter(x=rolling_mean.index, y=rolling_mean, mode="lines",
                             name=f"Rolling Mean ({window})", line=dict(color=PALETTE[2], width=2.5)))
    fig.add_trace(go.Scatter(x=rolling_std.index, y=rolling_std, mode="lines",
                             name=f"Rolling Std ({window})", line=dict(color=PALETTE[1], width=2),
                             yaxis="y2"))
    fig.update_layout(
        **DARK_LAYOUT,
        title=dict(text=f"Rolling Statistics (window={window})", font=dict(size=18, color="#A78BFA")),
        yaxis2=dict(title="Std Dev", overlaying="y", side="right",
                    showgrid=False, color=PALETTE[1]),
        height=400,
    )
    return fig


def plot_anomalies(ts: pd.Series) -> go.Figure:
    """Z-score based anomaly detection plot."""
    z = (ts - ts.mean()) / ts.std()
    anomalies = ts[np.abs(z) > 2.5]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ts.index, y=ts.values, mode="lines+markers",
                             name="Demand", line=dict(color=PALETTE[0], width=2),
                             marker=dict(size=4)))
    fig.add_trace(go.Scatter(x=anomalies.index, y=anomalies.values,
                             mode="markers", name="Anomaly",
                             marker=dict(color="#FF6584", size=12, symbol="x",
                                         line=dict(width=2, color="white"))))
    fig.update_layout(**DARK_LAYOUT,
                      title=dict(text="Anomaly Detection (Z-score > 2.5)",
                                 font=dict(size=18, color="#A78BFA")), height=380)
    return fig


def plot_forecast_table(results: list) -> go.Figure:
    """Show all model forecasts as a heatmap table."""
    if not results:
        return go.Figure()
    models = [r["model_name"] for r in results]
    periods = [str(d.date()) for d in results[0]["forecast"].index]
    z_vals  = [r["forecast"].values.tolist() for r in results]

    fig = go.Figure(go.Heatmap(
        z=z_vals, x=periods, y=models,
        colorscale="Viridis",
        text=[[f"{v:,.1f}" for v in row] for row in z_vals],
        texttemplate="%{text}",
        colorbar=dict(title="Demand"),
    ))
    fig.update_layout(**DARK_LAYOUT,
                      title=dict(text="Forecasted Values (All Models)",
                                 font=dict(size=18, color="#A78BFA")), height=400)
    return fig


def plot_kpi_gauges(metrics: dict) -> go.Figure:
    """Show MAPE and R2 as gauge charts."""
    fig = make_subplots(rows=1, cols=2,
                        specs=[[{"type": "indicator"}, {"type": "indicator"}]])
    mape = min(metrics.get("MAPE", 50), 100)
    r2   = max(min(metrics.get("R2", 0) * 100, 100), 0)
    fig.add_trace(go.Indicator(
        mode="gauge+number+delta",
        value=mape,
        title={"text": "MAPE (%) — Lower is Better"},
        delta={"reference": 20, "increasing": {"color": "#FF6584"}, "decreasing": {"color": "#43E97B"}},
        gauge={"axis": {"range": [0, 100]},
               "bar": {"color": "#6C63FF"},
               "steps": [{"range": [0, 10], "color": "rgba(67,233,123,0.3)"},
                         {"range": [10, 25], "color": "rgba(247,151,30,0.2)"},
                         {"range": [25, 100], "color": "rgba(255,101,132,0.2)"}],
               "threshold": {"line": {"color": "white", "width": 3}, "value": 20}},
    ), row=1, col=1)
    fig.add_trace(go.Indicator(
        mode="gauge+number",
        value=r2,
        title={"text": "R² Score × 100 — Higher is Better"},
        gauge={"axis": {"range": [0, 100]},
               "bar": {"color": "#43E97B"},
               "steps": [{"range": [0, 50], "color": "rgba(255,101,132,0.2)"},
                         {"range": [50, 80], "color": "rgba(247,151,30,0.2)"},
                         {"range": [80, 100], "color": "rgba(67,233,123,0.3)"}],
               },
    ), row=1, col=2)
    fig.update_layout(**DARK_LAYOUT, height=320,
                      title=dict(text="Forecast Accuracy KPIs",
                                 font=dict(size=18, color="#A78BFA")))
    return fig


# ─── utility ──────────────────────────────────────────────────────────────────

def _hex_to_rgb(hex_color: str) -> str:
    hex_color = hex_color.lstrip("#")
    r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    return f"{r},{g},{b}"
