# 📈 DemandIQ — Intelligent Demand Forecasting Platform

> A full-stack AI-powered demand forecasting system built with Streamlit, supporting **10+ forecasting models**, **multi-format data ingestion**, and **LLM-powered insights** via Groq & OpenAI.

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure API Keys (Optional but Recommended)
```bash
copy .env.example .env
# Edit .env and add your Groq / OpenAI API keys
```

### 3. Run the App
```bash
streamlit run app.py
```

---

## 🗂️ Supported File Formats

| Format | Extension | Notes |
|--------|-----------|-------|
| CSV | `.csv` | Auto-detects delimiters (`,` `;` `\t` `|`) |
| Excel | `.xlsx`, `.xls` | Multi-sheet support, picks largest sheet |
| JSON | `.json` | Nested/flat JSON, array or object |
| Parquet | `.parquet` | High-performance columnar format |
| XML | `.xml` | Tree-structured and attribute-based |
| Text | `.txt`, `.tsv` | Delimited or plain text |
| PDF | `.pdf` | Table and text extraction via pdfplumber |

---

## 🧠 Forecasting Models

### Classical
- **ARIMA** — Auto-order selection via pmdarima
- **SARIMA** — Seasonal ARIMA with auto grid search
- **Exponential Smoothing (ETS)** — Additive trend & seasonality
- **Holt-Winters** — Multiplicative seasonal model

### Machine Learning
- **XGBoost** — Gradient boosting with lag/calendar features
- **LightGBM** — Fast gradient boosting
- **Random Forest** — Ensemble tree model
- **Ridge Regression** — Regularised linear with feature scaling

### Deep Learning / Advanced
- **LSTM (PyTorch)** — 2-layer LSTM with dropout
- **Prophet** — Facebook's time-series model with CI bands

---

## 🤖 AI Features (Groq / OpenAI)

- **Demand Insights** — Business interpretation of forecast results
- **Risk Analysis** — Supply chain risk scoring and mitigation
- **Strategic Recommendations** — 5–7 actionable recommendations
- **Model Explainer** — Plain-English model explanation
- **Anomaly Detection** — AI explains detected demand spikes/dips
- **AI Chat** — Free-form Q&A about your forecast

> **Free Option:** Get a free Groq API key at [console.groq.com](https://console.groq.com) (uses LLaMA-3.3-70B)

---

## 📊 App Pages

| Page | Description |
|------|-------------|
| 🏠 Home | Overview and quick-start guide |
| 📂 Data Upload | Upload any file, preview data |
| 🔍 Explore Data | EDA: distribution, correlation, seasonality, anomalies |
| ⚙️ Configure & Train | Select columns, models, frequency, horizon |
| 📊 Forecast Results | Interactive charts, metrics comparison |
| 🤖 AI Insights | LLM-powered demand insights and strategy |
| 💬 AI Chat | Conversational AI about your forecast |
| 📥 Export | Download CSV / Excel reports |

---

## 📁 Project Structure

```
Forecasting_Model/
├── app.py               # Main Streamlit application
├── config.py            # Global configuration
├── data_ingestion.py    # Multi-format file reader
├── preprocessing.py     # Feature engineering pipeline
├── models.py            # All 10 forecasting models
├── ai_suggestions.py    # Groq/OpenAI AI layer
├── visualizations.py    # Plotly dark-theme charts
├── requirements.txt     # Python dependencies
├── .env.example         # API key template
└── README.md
```

---

## 🏭 Supported Industries

Retail, Automotive, Healthcare, Manufacturing, Food & Beverage,  
Logistics, Technology, Energy, Finance, Agriculture, Fashion, Real Estate

---

## 📦 Key Dependencies

- `streamlit` — Frontend
- `prophet` — Meta's time-series forecasting
- `xgboost`, `lightgbm` — Gradient boosting
- `torch` — PyTorch LSTM
- `statsmodels`, `pmdarima` — Classical time-series
- `plotly` — Interactive charts
- `pdfplumber` — PDF extraction
- `groq`, `openai` — LLM API clients
