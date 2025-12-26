"""
Streamlit App for Automobile Sales Demand Forecasting

This is a simple Streamlit application to demonstrate the demand forecasting model.
"""
import os
import sys
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

# Add the parent directory to the path to import our modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.visualize import plot_forecast, plot_forecast_with_intervals
from src.models import load_model
from src.data_ingest import load_data

# Set page config
st.set_page_config(
    page_title="Auto Sales Forecast",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown(
    """
    <style>
    .main-header {font-size: 24px; color: #1f77b4; margin-bottom: 20px;}
    .sub-header {font-size: 20px; color: #2c3e50; margin: 15px 0px 10px 0px;}
    .info-text {font-size: 14px; color: #7f8c8d;}
    .stButton>button {background-color: #1f77b4; color: white;}
    .stSelectbox>div>div>div>div {color: #2c3e50;}
    </style>
    """,
    unsafe_allow_html=True
)

# App title and description
st.title("🚗 Automobile Sales Demand Forecasting")
st.markdown(
    """
    This application demonstrates a demand forecasting model for automobile sales.
    Upload your sales data or use the sample data to generate forecasts.
    """
)

# Sidebar for user inputs
st.sidebar.header("Settings")

# File uploader
uploaded_file = st.sidebar.file_uploader(
    "Upload your sales data (CSV)",
    type=["csv"],
    help="Upload a CSV file with at least 'date' and 'sales' columns."
)

# Model selection
model_option = st.sidebar.selectbox(
    "Select Forecasting Model",
    ["Exponential Smoothing", "XGBoost", "LightGBM"],
    index=0,
    help="Choose the forecasting model to use."
)

# Forecast horizon
forecast_horizon = st.sidebar.slider(
    "Forecast Horizon (days)",
    min_value=7,
    max_value=90,
    value=30,
    step=1,
    help="Number of days to forecast into the future."
)

# Confidence interval
show_ci = st.sidebar.checkbox(
    "Show Prediction Intervals",
    value=True,
    help="Display 95% prediction intervals around the forecast."
)

# Sample data
@st.cache_data
def load_sample_data():
    """Generate sample sales data for demonstration."""
    date_rng = pd.date_range(start='2022-01-01', end='2023-01-01', freq='D')
    np.random.seed(42)
    trend = np.linspace(100, 200, len(date_rng))
    seasonality = 50 * np.sin(2 * np.pi * np.arange(len(date_rng)) / 365)
    noise = np.random.normal(0, 10, len(date_rng))
    sales = trend + seasonality + noise
    
    # Ensure no negative sales
    sales = np.maximum(sales, 0)
    
    return pd.DataFrame({
        'date': date_rng,
        'sales': sales.astype(int)
    })

# Load data
data = None
if uploaded_file is not None:
    try:
        data = pd.read_csv(uploaded_file)
        # Ensure required columns exist
        if 'date' not in data.columns or 'sales' not in data.columns:
            st.error("Error: The uploaded file must contain 'date' and 'sales' columns.")
            data = None
        else:
            data['date'] = pd.to_datetime(data['date'])
            st.success("Data loaded successfully!")
    except Exception as e:
        st.error(f"Error loading file: {str(e)}")
else:
    data = load_sample_data()
    st.info("Using sample data. Upload your own data using the sidebar.")

# Display data summary
if data is not None:
    st.subheader("Data Preview")
    st.dataframe(data.head())
    
    # Basic statistics
    st.subheader("Data Statistics")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Records", len(data))
    with col2:
        st.metric("Date Range", f"{data['date'].min().date()} to {data['date'].max().date()}")
    with col3:
        st.metric("Average Daily Sales", f"{data['sales'].mean():.1f}")
    
    # Plot historical data
    st.subheader("Historical Sales")
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(data['date'], data['sales'], label='Historical Sales')
    ax.set_title('Historical Sales Data')
    ax.set_xlabel('Date')
    ax.set_ylabel('Sales')
    ax.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    st.pyplot(fig)
    
    # Generate forecast (placeholder - in a real app, this would use the actual model)
    st.subheader("Generate Forecast")
    if st.button("Generate Forecast"):
        with st.spinner('Generating forecast...'):
            # In a real app, this would load and use the actual trained model
            # For now, we'll create a simple forecast as a placeholder
            last_date = data['date'].max()
            forecast_dates = pd.date_range(
                start=last_date + timedelta(days=1),
                periods=forecast_horizon,
                freq='D'
            )
            
            # Simple forecast (trend + seasonality)
            last_sales = data['sales'].values
            trend = np.polyfit(range(len(last_sales)), last_sales, 1)[0]
            
            # Add some seasonality
            seasonal_pattern = 0.1 * np.sin(2 * np.pi * np.arange(forecast_horizon) / 7)
            forecast_values = last_sales[-1] + trend * np.arange(1, forecast_horizon + 1) + seasonal_pattern * np.std(last_sales)
            
            # Ensure no negative forecasts
            forecast_values = np.maximum(forecast_values, 0)
            
            # Create forecast dataframe
            forecast_df = pd.DataFrame({
                'date': forecast_dates,
                'forecast': forecast_values,
                'lower': forecast_values * 0.9,  # Placeholder for prediction intervals
                'upper': forecast_values * 1.1   # Placeholder for prediction intervals
            })
            
            # Plot the forecast
            st.subheader(f"{forecast_horizon}-Day Sales Forecast")
            
            if show_ci:
                fig = plot_forecast_with_intervals(
                    history=data,
                    forecast=forecast_df,
                    time_col='date',
                    actual_col='sales',
                    forecast_col='forecast',
                    lower_col='lower',
                    upper_col='upper',
                    title=f'{forecast_horizon}-Day Sales Forecast',
                    show=False
                )
            else:
                fig = plot_forecast(
                    history=data,
                    forecast=forecast_df,
                    time_col='date',
                    actual_col='sales',
                    forecast_col='forecast',
                    title=f'{forecast_horizon}-Day Sales Forecast',
                    show=False
                )
            
            st.pyplot(fig)
            
            # Show forecast summary
            st.subheader("Forecast Summary")
            st.dataframe(forecast_df.set_index('date').style.format({
                'forecast': '{:,.0f}',
                'lower': '{:,.0f}',
                'upper': '{:,.0f}'
            }))
            
            # Download forecast
            csv = forecast_df.to_csv(index=False)
            st.download_button(
                label="Download Forecast as CSV",
                data=csv,
                file_name=f'sales_forecast_{datetime.now().strftime("%Y%m%d")}.csv',
                mime='text/csv',
            )

# Add some space at the bottom
st.markdown("---")
st.markdown(
    """
    ### About
    This is a demo application for automobile sales demand forecasting.
    
    **Features:**
    - Upload your own sales data or use the sample data
    - Multiple forecasting models (placeholder)
    - Adjustable forecast horizon
    - Interactive visualization
    
    **Note:** This is a demo version with placeholder forecasting logic.
    In a production environment, this would use the trained models from the `models/` directory.
    """
)
