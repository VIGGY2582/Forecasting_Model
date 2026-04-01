"""
AI Suggestions Layer — uses Groq (primary) or OpenAI (fallback) to generate
intelligent demand forecasting insights, risk analysis, and recommendations.
"""

import os
import json
import requests
from config import GROQ_API_KEY, OPENAI_API_KEY


# ─── Groq helper ─────────────────────────────────────────────────────────────

GROQ_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL    = "llama-3.3-70b-versatile"


def _call_groq(messages: list, max_tokens: int = 1200) -> str:
    if not GROQ_API_KEY:
        return None
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": GROQ_MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.6,
    }
    try:
        resp = requests.post(GROQ_ENDPOINT, headers=headers, json=payload, timeout=30)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return None


def _call_openai(messages: list, max_tokens: int = 1200) -> str:
    if not OPENAI_API_KEY:
        return None
    try:
        from openai import OpenAI
        client = OpenAI(api_key=OPENAI_API_KEY)
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            max_tokens=max_tokens,
            temperature=0.6,
        )
        return resp.choices[0].message.content.strip()
    except Exception:
        return None


def _call_ai(messages: list, max_tokens: int = 1200) -> str:
    """Try Groq first, then OpenAI, then fallback."""
    result = _call_groq(messages, max_tokens)
    if result:
        return result
    result = _call_openai(messages, max_tokens)
    if result:
        return result
    return _rule_based_fallback(messages)


def _rule_based_fallback(messages: list) -> str:
    """Simple rule-based response when no API key is available."""
    content = messages[-1]["content"] if messages else ""
    if "risk" in content.lower():
        return (
            "⚠️ **Risk Analysis (Offline Mode)**\n\n"
            "- Monitor stockout risk for top-selling SKUs.\n"
            "- High seasonality detected — build buffer stock 4–6 weeks ahead of peaks.\n"
            "- Supply chain disruptions may inflate lead times; consider dual-sourcing.\n"
            "- Review safety stock levels quarterly."
        )
    if "recommend" in content.lower() or "strateg" in content.lower():
        return (
            "🔮 **Strategic Recommendations (Offline Mode)**\n\n"
            "1. Align procurement cycles with forecast peaks.\n"
            "2. Use dynamic safety stock calculations based on demand variability.\n"
            "3. Implement ABC analysis to prioritise high-value items.\n"
            "4. Review forecast accuracy monthly — retrain models on new data.\n"
            "5. Collaborate with sales teams to incorporate market intelligence."
        )
    return (
        "📊 **AI Insights (Offline Mode)**\n\n"
        "Configure your GROQ_API_KEY or OPENAI_API_KEY in the `.env` file "
        "to enable real-time AI-powered demand insights and recommendations."
    )


# ─── Public functions ────────────────────────────────────────────────────────

def get_demand_insights(
    company_type: str,
    target_col: str,
    date_range: tuple,
    metrics: dict,
    best_model: str,
    forecast_summary: dict,
) -> str:
    """Generate overall demand insights for the company."""
    prompt = f"""
You are a world-class demand planning expert.

Company Type: {company_type}
Target Column (demand metric): {target_col}
Data Date Range: {date_range[0]} to {date_range[1]}
Best Performing Model: {best_model}
Model Accuracy Metrics:
  - MAE:  {metrics.get('MAE')}
  - RMSE: {metrics.get('RMSE')}
  - MAPE: {metrics.get('MAPE')}%
  - R²:   {metrics.get('R2')}

Forecast Summary (next periods):
{json.dumps(forecast_summary, indent=2, default=str)}

Provide:
1. A concise interpretation of the forecast results.
2. What the model accuracy means in business terms.
3. Key demand patterns or trends observed.
4. Practical next steps for this specific company type.

Use markdown formatting with emojis. Be specific and actionable.
"""
    messages = [
        {"role": "system", "content": "You are an expert demand planning and supply chain AI assistant."},
        {"role": "user", "content": prompt},
    ]
    return _call_ai(messages, max_tokens=1000)


def get_risk_analysis(
    company_type: str,
    forecast_values: list,
    historical_std: float,
    mape: float,
) -> str:
    prompt = f"""
You are a supply chain risk expert.

Company Type: {company_type}
Forecast uncertainty (historical std dev): {historical_std:.2f}
Forecast MAPE (error %): {mape:.2f}%
Predicted demand values (next periods): {[round(v, 2) for v in forecast_values[:12]]}

Analyse:
1. Stockout and overstock risks based on the forecast variance.
2. Supply chain vulnerabilities specific to {company_type}.
3. Demand volatility assessment.
4. Risk mitigation strategies with priority levels (HIGH/MEDIUM/LOW).

Use markdown with emojis and bullet points. Be specific.
"""
    messages = [
        {"role": "system", "content": "You are a supply chain risk management expert."},
        {"role": "user",   "content": prompt},
    ]
    return _call_ai(messages, max_tokens=900)


def get_strategic_recommendations(
    company_type: str,
    best_model: str,
    forecast_trend: str,
    seasonal_pattern: str,
) -> str:
    prompt = f"""
You are a strategic demand planning consultant.

Company Type: {company_type}
Best Forecasting Model: {best_model}
Forecast Trend: {forecast_trend}
Seasonal Pattern: {seasonal_pattern}

Provide 5–7 highly actionable strategic recommendations for this company to:
1. Optimise inventory and procurement.
2. Align production or service capacity with forecasted demand.
3. Leverage the identified trend and seasonality.
4. Improve forecast accuracy over time.
5. Implement technology and process improvements.

Format as a numbered list with clear headings. Use markdown and emojis.
"""
    messages = [
        {"role": "system", "content": "You are a strategic demand planning and supply chain consultant."},
        {"role": "user",   "content": prompt},
    ]
    return _call_ai(messages, max_tokens=1000)


def get_model_explanation(model_name: str, metrics: dict, company_type: str) -> str:
    prompt = f"""
Explain the {model_name} forecasting model to a business analyst at a {company_type} company.
Metrics achieved:
  MAE={metrics.get('MAE')}, RMSE={metrics.get('RMSE')}, 
  MAPE={metrics.get('MAPE')}%, R²={metrics.get('R2')}

Include:
1. How the model works (plain English, no heavy math).
2. Why these metrics are good/bad for this use case.
3. When this model works best.
4. Its limitations and when to switch models.

Use markdown with emojis, max 300 words.
"""
    messages = [
        {"role": "system", "content": "You are an AI/ML expert who explains models in plain business language."},
        {"role": "user",   "content": prompt},
    ]
    return _call_ai(messages, max_tokens=500)


def chat_with_ai(user_message: str, context: dict) -> str:
    """Free-form chat with AI about the forecast."""
    system = (
        f"You are DemandIQ, an intelligent demand forecasting assistant for a "
        f"{context.get('company_type', 'business')} company. "
        f"You have access to their demand forecast data. "
        f"Best model: {context.get('best_model', 'N/A')}. "
        f"Target metric: {context.get('target_col', 'demand')}. "
        f"Answer questions concisely and helpfully. Use markdown."
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user",   "content": user_message},
    ]
    return _call_ai(messages, max_tokens=700)


def detect_anomalies_ai(anomaly_data: list, company_type: str) -> str:
    prompt = f"""
You are an anomaly detection expert for demand forecasting.

Company Type: {company_type}
Detected anomaly periods and values: {json.dumps(anomaly_data[:20], default=str)}

For each anomaly:
1. Provide a likely business explanation.
2. Classify it (spike, dip, structural break).
3. Recommend whether to include or exclude it from the model.
4. Suggest corrective actions.

Use markdown with emojis.
"""
    messages = [
        {"role": "system", "content": "You are a demand anomaly detection and analysis expert."},
        {"role": "user",   "content": prompt},
    ]
    return _call_ai(messages, max_tokens=700)
