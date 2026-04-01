"""
DemandIQ — Intelligent Demand Forecasting Platform
Main Streamlit Application
"""

import os
import io
import warnings
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

warnings.filterwarnings("ignore")

# ── Page config (MUST be first) ───────────────────────────────────────────────
st.set_page_config(
    page_title="DemandIQ — Demand Forecasting",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Internal modules ──────────────────────────────────────────────────────────
from config import (COMPANY_TYPES, SUPPORTED_EXTENSIONS, ALL_MODELS,
                    CLASSICAL_MODELS, ML_MODELS, DL_MODELS, FREQ_OPTIONS,
                    METRIC_DESCRIPTIONS, APP_VERSION)
from data_ingestion import load_file, get_file_info
from preprocessing import (detect_target_and_date, prepare_time_series,
                            full_ml_pipeline, describe_dataset, get_train_test_split)
from models import run_model, compare_models
from visualizations import (plot_time_series, plot_forecast, plot_metrics_comparison,
                             plot_distribution, plot_correlation_heatmap,
                             plot_seasonal_decomposition, plot_rolling_stats,
                             plot_anomalies, plot_forecast_table, plot_kpi_gauges)
from ai_suggestions import (get_demand_insights, get_risk_analysis,
                             get_strategic_recommendations, get_model_explanation,
                             chat_with_ai, detect_anomalies_ai)

# ═══════════════════════════════════════════════════════════════════════════════
# GLOBAL CSS — Premium dark theme
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

:root {
    --bg-primary:   #0F1117;
    --bg-card:      #1A1D2E;
    --bg-card2:     #14162B;
    --accent:       #6C63FF;
    --accent2:      #A78BFA;
    --accent3:      #43E97B;
    --danger:       #FF6584;
    --text:         #E2E8F0;
    --text-muted:   #94A3B8;
    --border:       rgba(108,99,255,0.2);
    --glow:         rgba(108,99,255,0.15);
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
    background-color: var(--bg-primary) !important;
    color: var(--text) !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0D0F1E 0%, #14162B 100%) !important;
    border-right: 1px solid var(--border);
}
section[data-testid="stSidebar"] * { color: var(--text) !important; }

/* Metric cards */
[data-testid="stMetric"] {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1.2rem !important;
    box-shadow: 0 4px 24px var(--glow);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
[data-testid="stMetric"]:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 32px var(--glow);
}
[data-testid="stMetricLabel"] { color: var(--text-muted) !important; font-size: 0.82rem !important; }
[data-testid="stMetricValue"] { color: var(--accent2) !important; font-weight: 700 !important; }

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, var(--accent) 0%, #8B5CF6 100%) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.6rem 1.8rem !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    box-shadow: 0 4px 20px rgba(108,99,255,0.4) !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 32px rgba(108,99,255,0.6) !important;
}

/* Selectboxes, sliders, inputs */
.stSelectbox > div > div, .stMultiSelect > div > div {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--text) !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: var(--bg-card) !important;
    border-radius: 12px !important;
    padding: 4px !important;
    gap: 4px;
    border: 1px solid var(--border);
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px !important;
    color: var(--text-muted) !important;
    font-weight: 500 !important;
    padding: 8px 20px !important;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, var(--accent), #8B5CF6) !important;
    color: #fff !important;
}

/* DataFrame */
.stDataFrame { border-radius: 12px !important; border: 1px solid var(--border) !important; }

/* Section cards */
.card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 1.5rem 2rem;
    margin-bottom: 1.5rem;
    box-shadow: 0 4px 24px var(--glow);
}

/* Hero banner */
.hero {
    background: linear-gradient(135deg, #0D0F1E 0%, #1A1D2E 50%, #0F1117 100%);
    border: 1px solid var(--border);
    border-radius: 24px;
    padding: 2.5rem 3rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: "";
    position: absolute; top: -50%; left: -50%;
    width: 200%; height: 200%;
    background: radial-gradient(circle at 30% 40%, rgba(108,99,255,0.12) 0%, transparent 60%),
                radial-gradient(circle at 70% 60%, rgba(167,139,250,0.08) 0%, transparent 50%);
    pointer-events: none;
}
.hero-title {
    font-size: 2.8rem; font-weight: 800;
    background: linear-gradient(135deg, #A78BFA, #6C63FF, #43E97B);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text; line-height: 1.2;
}
.hero-sub { color: var(--text-muted); font-size: 1.1rem; margin-top: 0.5rem; }

/* Insight boxes */
.insight-box {
    background: linear-gradient(135deg, rgba(108,99,255,0.08), rgba(167,139,250,0.05));
    border: 1px solid rgba(108,99,255,0.3);
    border-radius: 16px;
    padding: 1.5rem;
    margin: 1rem 0;
}
.risk-box {
    background: linear-gradient(135deg, rgba(255,101,132,0.08), rgba(255,101,132,0.03));
    border: 1px solid rgba(255,101,132,0.3);
    border-radius: 16px;
    padding: 1.5rem;
    margin: 1rem 0;
}
.success-box {
    background: linear-gradient(135deg, rgba(67,233,123,0.08), rgba(67,233,123,0.03));
    border: 1px solid rgba(67,233,123,0.3);
    border-radius: 16px;
    padding: 1.5rem;
    margin: 1rem 0;
}

/* Progress bar */
.stProgress > div > div { background: linear-gradient(90deg, var(--accent), #43E97B) !important; }

/* Expander */
.streamlit-expanderHeader {
    background: var(--bg-card) !important;
    border-radius: 10px !important;
    border: 1px solid var(--border) !important;
    color: var(--accent2) !important;
    font-weight: 600 !important;
}
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# SESSION STATE INITIALISATION
# ═══════════════════════════════════════════════════════════════════════════════
def init_state():
    defaults = {
        "page": "🏠 Home",
        "company_type": None,
        "company_name": "",
        "raw_df": None,
        "filename": None,
        "file_info": None,
        "ts": None,
        "date_col": None,
        "target_col": None,
        "freq": "M",
        "train": None,
        "test": None,
        "results": [],
        "metrics_df": None,
        "best_model": None,
        "chat_history": [],
        "ai_insights": None,
        "ai_risk": None,
        "ai_recs": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()


# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 1rem 0 0.5rem;">
        <div style="font-size:2.5rem;">📈</div>
        <div style="font-size:1.3rem; font-weight:800; 
                    background:linear-gradient(135deg,#A78BFA,#6C63FF,#43E97B);
                    -webkit-background-clip:text; -webkit-text-fill-color:transparent;">
            DemandIQ
        </div>
        <div style="font-size:0.75rem; color:#64748B; margin-top:2px;">v""" + APP_VERSION + """</div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()

    PAGES = [
        "🏠 Home",
        "📂 Data Upload",
        "🔍 Explore Data",
        "⚙️ Configure & Train",
        "📊 Forecast Results",
        "🤖 AI Insights",
        "💬 AI Chat",
        "📥 Export",
    ]
    page = st.radio("Navigation", PAGES, index=PAGES.index(st.session_state.page),
                    label_visibility="collapsed")
    st.session_state.page = page

    st.divider()
    # Company selector (persists across pages)
    if st.session_state.company_type is None:
        st.session_state.company_type = COMPANY_TYPES[0]

    st.markdown("<p style='color:#94A3B8;font-size:0.8rem;font-weight:600;'>COMPANY SETTINGS</p>",
                unsafe_allow_html=True)
    st.session_state.company_name = st.text_input(
        "Company Name", value=st.session_state.company_name, placeholder="e.g. Acme Corp")
    st.session_state.company_type = st.selectbox(
        "Industry Type", COMPANY_TYPES,
        index=COMPANY_TYPES.index(st.session_state.company_type))

    # API keys (optional)
    st.divider()
    st.markdown("<p style='color:#94A3B8;font-size:0.8rem;font-weight:600;'>🔑 API KEYS (OPTIONAL)</p>",
                unsafe_allow_html=True)
    groq_key = st.text_input("Groq API Key", type="password",
                             value=os.getenv("GROQ_API_KEY", ""),
                             placeholder="gsk_...")
    openai_key = st.text_input("OpenAI API Key", type="password",
                               value=os.getenv("OPENAI_API_KEY", ""),
                               placeholder="sk-...")
    if groq_key:
        os.environ["GROQ_API_KEY"] = groq_key
    if openai_key:
        os.environ["OPENAI_API_KEY"] = openai_key

    st.divider()
    if st.session_state.raw_df is not None:
        info = st.session_state.file_info or {}
        st.markdown(f"""
        <div style="background:rgba(108,99,255,0.1);border:1px solid rgba(108,99,255,0.3);
                    border-radius:12px;padding:0.8rem;font-size:0.82rem;">
            📄 <b>{info.get('filename','')}</b><br>
            Rows: <b>{info.get('rows',0):,}</b> | Cols: <b>{info.get('columns',0)}</b><br>
            Memory: <b>{info.get('memory_mb',0)} MB</b>
        </div>
        """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: HOME
# ═══════════════════════════════════════════════════════════════════════════════
if st.session_state.page == "🏠 Home":
    st.markdown("""
    <div class="hero">
        <div class="hero-title">📈 DemandIQ</div>
        <div class="hero-sub">Intelligent Demand Forecasting Platform powered by Classical AI, 
        Machine Learning & Large Language Models</div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    cards = [
        ("🗂️", "Any File Format", "CSV, Excel, JSON, Parquet, XML, PDF, TXT"),
        ("🧠", "10+ AI Models", "ARIMA, SARIMA, Prophet, LSTM, XGBoost & more"),
        ("🤖", "LLM Insights", "Groq LLaMA & OpenAI GPT powered recommendations"),
        ("📊", "Rich Analytics", "Interactive Plotly charts with seasonality & anomaly detection"),
    ]
    for col, (icon, title, desc) in zip([c1, c2, c3, c4], cards):
        col.markdown(f"""
        <div class="card" style="text-align:center;min-height:160px;">
            <div style="font-size:2.2rem;">{icon}</div>
            <div style="font-size:1.05rem;font-weight:700;color:#A78BFA;margin:0.5rem 0;">{title}</div>
            <div style="font-size:0.85rem;color:#94A3B8;">{desc}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### 🚀 Quick Start")
    steps = [
        ("1", "Set Company", "Select your industry type in the sidebar"),
        ("2", "Upload Data", "Go to 📂 Data Upload and drop any file"),
        ("3", "Configure", "Pick date/target columns and forecast models"),
        ("4", "Forecast", "Train models and view AI-powered predictions"),
        ("5", "AI Insights", "Get LLM-powered demand insights and strategy"),
    ]
    cols = st.columns(5)
    for col, (num, title, desc) in zip(cols, steps):
        col.markdown(f"""
        <div class="card" style="text-align:center;min-height:150px;">
            <div style="font-size:1.8rem;font-weight:800;
                        background:linear-gradient(135deg,#6C63FF,#43E97B);
                        -webkit-background-clip:text;-webkit-text-fill-color:transparent;">
                {num}
            </div>
            <div style="font-weight:600;color:#A78BFA;margin:0.3rem 0;">{title}</div>
            <div style="font-size:0.82rem;color:#94A3B8;">{desc}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### 🏭 Supported Industries")
    icols = st.columns(4)
    icons = ["🛒","🚗","💊","🏭","🍔","🚚","💻","⚡","💰","🌾","👗","🏠"]
    for i, (ct, ico) in enumerate(zip(COMPANY_TYPES, icons)):
        icols[i % 4].markdown(f"""
        <div style="background:rgba(108,99,255,0.06);border:1px solid rgba(108,99,255,0.15);
                    border-radius:10px;padding:0.6rem 1rem;margin:0.25rem 0;
                    font-size:0.88rem;color:#CBD5E1;">
            {ico} {ct}
        </div>
        """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: DATA UPLOAD
# ═══════════════════════════════════════════════════════════════════════════════
elif st.session_state.page == "📂 Data Upload":
    st.markdown('<div class="hero"><div class="hero-title">📂 Data Upload</div>'
                '<div class="hero-sub">Upload any file — we handle the rest</div></div>',
                unsafe_allow_html=True)

    ext_badges = "  ".join([f"`{e.upper()}`" for e in SUPPORTED_EXTENSIONS])
    st.markdown(f"**Supported formats:** {ext_badges}")

    uploaded = st.file_uploader(
        "Drop your data file here or click to browse",
        type=SUPPORTED_EXTENSIONS,
        help="We auto-detect delimiters, encodings, date columns and more.",
    )

    if uploaded:
        with st.spinner("🔄 Reading and analysing your file..."):
            try:
                df = load_file(uploaded)
                info = get_file_info(df, uploaded.name)
                st.session_state.raw_df    = df
                st.session_state.filename  = uploaded.name
                st.session_state.file_info = info
                # Reset downstream state
                for k in ["ts", "train", "test", "results", "metrics_df",
                           "best_model", "ai_insights", "ai_risk", "ai_recs"]:
                    st.session_state[k] = None if k not in ["results"] else []

                st.success(f"✅ Successfully loaded **{uploaded.name}**")
            except Exception as e:
                st.error(f"❌ Error loading file: {e}")
                st.stop()

    if st.session_state.raw_df is not None:
        df   = st.session_state.raw_df
        info = st.session_state.file_info

        # KPI row
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("📄 Rows",       f"{info['rows']:,}")
        k2.metric("📋 Columns",    info['columns'])
        k3.metric("📅 Date Cols",  len(info['date_columns']))
        k4.metric("🔢 Numeric",    len(info['numeric_columns']))
        k5.metric("⚠️ Missing",    f"{info['missing_values']:,}")

        if info.get("date_range"):
            st.info(f"📅 Date range detected: **{info['date_range'][0]}** → **{info['date_range'][1]}**")

        tab1, tab2, tab3 = st.tabs(["📋 Preview", "📊 Data Types", "📈 Quick Stats"])

        with tab1:
            st.dataframe(df.head(100), use_container_width=True, height=400)

        with tab2:
            dtype_df = pd.DataFrame({
                "Column": list(info["dtypes"].keys()),
                "Type": list(info["dtypes"].values()),
                "Non-Null": [df[c].notna().sum() for c in df.columns],
                "Null %": [(df[c].isnull().mean() * 100).round(1) for c in df.columns],
                "Unique": [df[c].nunique() for c in df.columns],
            })
            st.dataframe(dtype_df, use_container_width=True, height=380)

        with tab3:
            num_df = df.select_dtypes(include=np.number)
            if not num_df.empty:
                st.dataframe(num_df.describe().round(3).T, use_container_width=True)
            else:
                st.info("No numeric columns found.")

        st.markdown('<div class="success-box">✅ Data loaded! Head to <b>🔍 Explore Data</b> or jump straight to <b>⚙️ Configure & Train</b></div>',
                    unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: EXPLORE DATA
# ═══════════════════════════════════════════════════════════════════════════════
elif st.session_state.page == "🔍 Explore Data":
    st.markdown('<div class="hero"><div class="hero-title">🔍 Explore Data</div>'
                '<div class="hero-sub">Deep exploratory data analysis with interactive visualisations</div></div>',
                unsafe_allow_html=True)

    if st.session_state.raw_df is None:
        st.warning("⚠️ Please upload a dataset first (📂 Data Upload).")
        st.stop()

    df = st.session_state.raw_df
    stats = describe_dataset(df)
    num_cols = df.select_dtypes(include=np.number).columns.tolist()

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["📊 Distribution", "🔗 Correlation", "📈 Time Series", "🌿 Seasonality", "⚠️ Anomalies"])

    with tab1:
        col = st.selectbox("Select column to analyse", num_cols, key="dist_col")
        if col:
            st.plotly_chart(plot_distribution(df[col], col), use_container_width=True)
            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("Mean",     f"{df[col].mean():.2f}")
            mc2.metric("Std Dev",  f"{df[col].std():.2f}")
            mc3.metric("Skewness", f"{df[col].skew():.3f}")
            mc4.metric("Kurtosis", f"{df[col].kurtosis():.3f}")

    with tab2:
        if len(num_cols) > 1:
            corr = df[num_cols].corr()
            st.plotly_chart(plot_correlation_heatmap(corr), use_container_width=True)
        else:
            st.info("Need at least 2 numeric columns for correlation.")

    with tab3:
        date_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
        if date_cols and num_cols:
            tc1, tc2, tc3 = st.columns([2, 2, 1])
            sel_date = tc1.selectbox("Date column", date_cols, key="ts_date")
            sel_val  = tc2.selectbox("Value column", num_cols, key="ts_val")
            sel_win  = tc3.slider("Rolling window", 2, 24, 3, key="ts_win")
            ts_raw = df[[sel_date, sel_val]].dropna().sort_values(sel_date).set_index(sel_date)[sel_val]
            st.plotly_chart(plot_time_series(ts_raw, f"{sel_val} over Time"), use_container_width=True)
            st.plotly_chart(plot_rolling_stats(ts_raw, window=sel_win), use_container_width=True)
        else:
            st.info("Need at least one date column and one numeric column.")

    with tab4:
        date_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
        if date_cols and num_cols:
            s1, s2, s3 = st.columns([2, 2, 1])
            sd = s1.selectbox("Date column", date_cols, key="sd_date")
            sv = s2.selectbox("Value column", num_cols, key="sd_val")
            sf = s3.selectbox("Frequency", ["M", "Q", "W", "D"], key="sd_freq")
            ts_raw2 = df[[sd, sv]].dropna().sort_values(sd).set_index(sd)[sv]
            try:
                ts_res = ts_raw2.resample(sf).sum()
                st.plotly_chart(plot_seasonal_decomposition(ts_res, sf), use_container_width=True)
            except Exception as e:
                st.error(f"Seasonal decomposition failed: {e}")
        else:
            st.info("Need date + numeric columns for seasonal analysis.")

    with tab5:
        date_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
        if date_cols and num_cols:
            a1, a2 = st.columns(2)
            ad = a1.selectbox("Date column", date_cols, key="an_date")
            av = a2.selectbox("Value column", num_cols, key="an_val")
            ts_an = df[[ad, av]].dropna().sort_values(ad).set_index(ad)[av]
            st.plotly_chart(plot_anomalies(ts_an), use_container_width=True)
            z = (ts_an - ts_an.mean()) / ts_an.std()
            anom = ts_an[np.abs(z) > 2.5]
            if not anom.empty:
                st.markdown(f"**{len(anom)} anomalies detected**")
                anom_data = [{"date": str(d.date()), "value": float(v)}
                             for d, v in zip(anom.index, anom.values)]
                if st.button("🤖 Explain anomalies with AI"):
                    with st.spinner("Analysing anomalies..."):
                        result = detect_anomalies_ai(anom_data, st.session_state.company_type)
                    st.markdown(f'<div class="insight-box">{result}</div>', unsafe_allow_html=True)
        else:
            st.info("Need date + numeric columns for anomaly detection.")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: CONFIGURE & TRAIN
# ═══════════════════════════════════════════════════════════════════════════════
elif st.session_state.page == "⚙️ Configure & Train":
    st.markdown('<div class="hero"><div class="hero-title">⚙️ Configure & Train</div>'
                '<div class="hero-sub">Select columns, models, and training parameters</div></div>',
                unsafe_allow_html=True)

    if st.session_state.raw_df is None:
        st.warning("⚠️ Please upload a dataset first (📂 Data Upload).")
        st.stop()

    df = st.session_state.raw_df
    auto_date, auto_target = detect_target_and_date(df)

    all_cols  = df.columns.tolist()
    date_cols = [c for c in all_cols if pd.api.types.is_datetime64_any_dtype(df[c])] or all_cols
    num_cols  = df.select_dtypes(include=np.number).columns.tolist() or all_cols

    st.markdown("### 🗂️ Step 1 — Column Selection")
    col1, col2, col3 = st.columns(3)

    date_default = date_cols.index(auto_date) if auto_date and auto_date in date_cols else 0
    tgt_default  = num_cols.index(auto_target) if auto_target and auto_target in num_cols else 0

    sel_date = col1.selectbox("📅 Date / Time Column", date_cols, index=date_default)
    sel_tgt  = col2.selectbox("🎯 Target (Demand) Column", num_cols, index=tgt_default)
    sel_agg  = col3.selectbox("📐 Aggregation Method", ["sum", "mean", "median"])

    st.markdown("### ⏱️ Step 2 — Forecast Settings")
    fc1, fc2, fc3 = st.columns(3)
    freq_label   = fc1.selectbox("Frequency", list(FREQ_OPTIONS.keys()), index=2)
    horizon      = fc2.slider("Forecast Horizon (periods)", 1, 48, 12)
    test_ratio   = fc3.slider("Test Set Size (%)", 10, 40, 20) / 100
    sel_freq     = FREQ_OPTIONS[freq_label]

    st.markdown("### 🧠 Step 3 — Model Selection")
    st.markdown("**Classical Models**")
    cls_sel = st.multiselect("", CLASSICAL_MODELS, default=["ARIMA", "Exponential Smoothing (ETS)"],
                             key="cls_sel")
    st.markdown("**Machine Learning Models**")
    ml_sel = st.multiselect("", ML_MODELS, default=["XGBoost", "LightGBM"], key="ml_sel")
    st.markdown("**Deep Learning / Advanced**")
    dl_sel = st.multiselect("", DL_MODELS, default=["NeuralProphet"], key="dl_sel")

    selected_models = cls_sel + ml_sel + dl_sel

    if not selected_models:
        st.warning("⚠️ Please select at least one model.")
    else:
        st.markdown(f"**{len(selected_models)} model(s) selected:** " +
                    "  ".join([f"`{m}`" for m in selected_models]))

    st.divider()
    if st.button("🚀 Run Forecasting", disabled=not selected_models, use_container_width=True):
        with st.spinner("Preparing time series..."):
            try:
                ts = prepare_time_series(df, sel_date, sel_tgt, freq=sel_freq, agg=sel_agg)
                if len(ts) < 8:
                    st.error("❌ Too few data points after resampling. Try a finer frequency or larger dataset.")
                    st.stop()
                train, test = get_train_test_split(ts, sel_tgt, test_ratio=test_ratio)
                st.session_state.ts = ts
                st.session_state.train = train[sel_tgt]
                st.session_state.test  = test[sel_tgt]
                st.session_state.date_col   = sel_date
                st.session_state.target_col = sel_tgt
                st.session_state.freq       = sel_freq
            except Exception as e:
                st.error(f"❌ Preprocessing error: {e}")
                st.stop()

        results = []
        progress = st.progress(0, text="Training models...")
        for i, mname in enumerate(selected_models):
            progress.progress((i) / len(selected_models),
                              text=f"Training {mname}... ({i+1}/{len(selected_models)})")
            try:
                res = run_model(mname,
                                st.session_state.train,
                                st.session_state.test,
                                horizon, sel_freq)
                results.append(res)
                st.success(f"✅ {mname} — MAPE: {res['metrics']['MAPE']:.2f}%   R²: {res['metrics']['R2']:.4f}")
            except Exception as e:
                st.warning(f"⚠️ {mname} failed: {e}")

        progress.progress(1.0, text="All models trained!")

        if results:
            metrics_df = compare_models(results)
            best = metrics_df.index[0]
            st.session_state.results    = results
            st.session_state.metrics_df = metrics_df
            st.session_state.best_model = best
            st.session_state.ai_insights = None
            st.session_state.ai_risk     = None
            st.session_state.ai_recs     = None
            st.balloons()
            st.markdown(f'<div class="success-box">🏆 Best model: <b>{best}</b> — '
                        f'RMSE: {metrics_df.loc[best,"RMSE"]:.4f}  |  '
                        f'MAPE: {metrics_df.loc[best,"MAPE"]:.2f}%  |  '
                        f'R²: {metrics_df.loc[best,"R2"]:.4f}<br><br>'
                        f'Navigate to <b>📊 Forecast Results</b> to see charts!</div>',
                        unsafe_allow_html=True)
        else:
            st.error("❌ All models failed. Check your data or try a different configuration.")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: FORECAST RESULTS
# ═══════════════════════════════════════════════════════════════════════════════
elif st.session_state.page == "📊 Forecast Results":
    st.markdown('<div class="hero"><div class="hero-title">📊 Forecast Results</div>'
                '<div class="hero-sub">Visualise and compare all model forecasts</div></div>',
                unsafe_allow_html=True)

    if not st.session_state.results:
        st.warning("⚠️ No forecast results yet. Go to ⚙️ Configure & Train first.")
        st.stop()

    results    = st.session_state.results
    train      = st.session_state.train
    test       = st.session_state.test
    metrics_df = st.session_state.metrics_df
    best       = st.session_state.best_model

    # KPI row
    best_metrics = next(r["metrics"] for r in results if r["model_name"] == best)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("🏆 Best Model", best)
    k2.metric("📉 MAPE",  f"{best_metrics['MAPE']:.2f}%")
    k3.metric("📐 RMSE",  f"{best_metrics['RMSE']:.4f}")
    k4.metric("🎯 R²",    f"{best_metrics['R2']:.4f}")

    # Gauge KPIs
    st.plotly_chart(plot_kpi_gauges(best_metrics), use_container_width=True)

    tab1, tab2, tab3, tab4 = st.tabs(
        ["📈 Forecast Chart", "📊 Model Comparison", "🗺️ Forecast Heatmap", "📋 Raw Numbers"])

    with tab1:
        model_filter = st.multiselect("Show models:", [r["model_name"] for r in results],
                                      default=[best], key="fc_filter")
        filtered = [r for r in results if r["model_name"] in model_filter]
        fig = plot_forecast(train, test, filtered,
                            title=f"Demand Forecast — {st.session_state.company_type}")
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.plotly_chart(plot_metrics_comparison(metrics_df), use_container_width=True)
        st.markdown("#### 📋 Full Metrics Table")
        styled = metrics_df.style.background_gradient(cmap="RdYlGn_r", subset=["MAE","RMSE","MAPE"])\
                                 .background_gradient(cmap="RdYlGn", subset=["R2"])\
                                 .format("{:.4f}")
        st.dataframe(styled, use_container_width=True)

        with st.expander("ℹ️ What do these metrics mean?"):
            for m, desc in METRIC_DESCRIPTIONS.items():
                st.markdown(f"**{m}** — {desc}")

    with tab3:
        st.plotly_chart(plot_forecast_table(results), use_container_width=True)

    with tab4:
        fc_table = pd.DataFrame({r["model_name"]: r["forecast"] for r in results})
        fc_table.index = [str(d.date()) for d in fc_table.index]
        fc_table.index.name = "Forecast Period"
        st.dataframe(fc_table.round(2), use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: AI INSIGHTS
# ═══════════════════════════════════════════════════════════════════════════════
elif st.session_state.page == "🤖 AI Insights":
    st.markdown('<div class="hero"><div class="hero-title">🤖 AI Insights</div>'
                '<div class="hero-sub">LLM-powered demand intelligence and strategic recommendations</div></div>',
                unsafe_allow_html=True)

    if not st.session_state.results:
        st.warning("⚠️ Run the forecasting first (⚙️ Configure & Train).")
        st.stop()

    results  = st.session_state.results
    best     = st.session_state.best_model
    best_res = next(r for r in results if r["model_name"] == best)
    train    = st.session_state.train
    info     = st.session_state.file_info or {}
    ctype    = st.session_state.company_type
    tcol     = st.session_state.target_col

    forecast_summary = {
        str(d.date()): round(float(v), 2)
        for d, v in zip(best_res["forecast"].index[:6], best_res["forecast"].values[:6])
    }

    tab1, tab2, tab3, tab4 = st.tabs(
        ["💡 Demand Insights", "⚠️ Risk Analysis", "🗺️ Strategy", "🔬 Model Explainer"])

    with tab1:
        if st.session_state.ai_insights is None:
            if st.button("💡 Generate Demand Insights", use_container_width=True):
                with st.spinner("🤖 AI is analysing your demand data..."):
                    date_range = info.get("date_range", ("N/A", "N/A"))
                    st.session_state.ai_insights = get_demand_insights(
                        ctype, tcol, date_range, best_res["metrics"], best, forecast_summary)
        if st.session_state.ai_insights:
            st.markdown(f'<div class="insight-box">{st.session_state.ai_insights}</div>',
                        unsafe_allow_html=True)

    with tab2:
        if st.session_state.ai_risk is None:
            if st.button("⚠️ Analyse Demand Risks", use_container_width=True):
                with st.spinner("🤖 Evaluating supply chain risks..."):
                    st.session_state.ai_risk = get_risk_analysis(
                        ctype,
                        best_res["forecast"].values.tolist(),
                        float(train.std()),
                        best_res["metrics"]["MAPE"],
                    )
        if st.session_state.ai_risk:
            st.markdown(f'<div class="risk-box">{st.session_state.ai_risk}</div>',
                        unsafe_allow_html=True)

    with tab3:
        if st.session_state.ai_recs is None:
            forecast_vals = best_res["forecast"].values
            if len(forecast_vals) >= 2:
                trend = "upward 📈" if forecast_vals[-1] > forecast_vals[0] else "downward 📉"
            else:
                trend = "stable ➡️"
            seasonal = "seasonal patterns observed" if len(train) >= 12 else "limited seasonal data"
            if st.button("🗺️ Generate Strategic Recommendations", use_container_width=True):
                with st.spinner("🤖 Building strategic recommendations..."):
                    st.session_state.ai_recs = get_strategic_recommendations(
                        ctype, best, trend, seasonal)
        if st.session_state.ai_recs:
            st.markdown(f'<div class="insight-box">{st.session_state.ai_recs}</div>',
                        unsafe_allow_html=True)

    with tab4:
        sel_model = st.selectbox("Select model to explain", [r["model_name"] for r in results])
        sel_res   = next(r for r in results if r["model_name"] == sel_model)
        if st.button("🔬 Explain This Model", use_container_width=True):
            with st.spinner("🤖 Generating model explanation..."):
                explanation = get_model_explanation(sel_model, sel_res["metrics"], ctype)
            st.markdown(f'<div class="insight-box">{explanation}</div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: AI CHAT
# ═══════════════════════════════════════════════════════════════════════════════
elif st.session_state.page == "💬 AI Chat":
    st.markdown('<div class="hero"><div class="hero-title">💬 AI Chat</div>'
                '<div class="hero-sub">Ask anything about your demand forecast</div></div>',
                unsafe_allow_html=True)

    context = {
        "company_type": st.session_state.company_type,
        "best_model":   st.session_state.best_model or "N/A",
        "target_col":   st.session_state.target_col or "demand",
    }

    if st.session_state.chat_history:
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"],
                                 avatar="🤖" if msg["role"] == "assistant" else "👤"):
                st.markdown(msg["content"])

    prompt = st.chat_input("Ask about your demand forecast, risks, strategy...")
    if prompt:
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar="👤"):
            st.markdown(prompt)
        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("Thinking..."):
                response = chat_with_ai(prompt, context)
            st.markdown(response)
        st.session_state.chat_history.append({"role": "assistant", "content": response})

    if st.button("🗑️ Clear Chat", use_container_width=False):
        st.session_state.chat_history = []
        st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: EXPORT
# ═══════════════════════════════════════════════════════════════════════════════
elif st.session_state.page == "📥 Export":
    st.markdown('<div class="hero"><div class="hero-title">📥 Export Results</div>'
                '<div class="hero-sub">Download your forecasts and reports in multiple formats</div></div>',
                unsafe_allow_html=True)

    if not st.session_state.results:
        st.warning("⚠️ No results to export yet. Run the forecast first.")
        st.stop()

    results    = st.session_state.results
    train      = st.session_state.train
    test       = st.session_state.test
    best       = st.session_state.best_model
    metrics_df = st.session_state.metrics_df

    e1, e2, e3 = st.columns(3)

    # Forecast CSV
    fc_df = pd.DataFrame({r["model_name"]: r["forecast"] for r in results})
    fc_df.index.name = "Date"
    fc_csv = fc_df.reset_index().to_csv(index=False).encode("utf-8")
    e1.download_button("📊 Download Forecast (CSV)", fc_csv,
                       "demand_forecast.csv", "text/csv", use_container_width=True)

    # Metrics CSV
    metrics_csv = metrics_df.reset_index().to_csv(index=False).encode("utf-8")
    e2.download_button("📋 Download Metrics (CSV)", metrics_csv,
                       "model_metrics.csv", "text/csv", use_container_width=True)

    # Full Excel report
    excel_buf = io.BytesIO()
    with pd.ExcelWriter(excel_buf, engine="openpyxl") as writer:
        if st.session_state.raw_df is not None:
            st.session_state.raw_df.head(5000).to_excel(writer, sheet_name="Raw Data", index=False)
        fc_df.reset_index().to_excel(writer, sheet_name="Forecasts", index=False)
        metrics_df.reset_index().to_excel(writer, sheet_name="Metrics")
        # Historical
        hist_df = pd.DataFrame({"Date": train.index, "Train_Actual": train.values})
        test_df = pd.DataFrame({"Date": test.index, "Test_Actual": test.values})
        for r in results:
            test_df[f"{r['model_name']}_Fitted"] = pd.Series(r["fitted"].values,
                                                              index=range(len(r["fitted"])))
        hist_df.to_excel(writer, sheet_name="Historical", index=False)
        test_df.to_excel(writer, sheet_name="Test Fitted", index=False)
    excel_buf.seek(0)
    e3.download_button("📑 Download Full Report (Excel)", excel_buf,
                       "demandiq_report.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       use_container_width=True)

    st.divider()
    st.markdown("### 📋 Forecast Preview")
    st.dataframe(fc_df.round(2), use_container_width=True)

    st.markdown("### 📊 Metrics Summary")
    st.dataframe(metrics_df.round(4), use_container_width=True)
