# Automobile Sales Demand Forecasting

This project implements a demand forecasting system for automobile sales using time series analysis and machine learning.

## Project Structure

```
demand-forecasting-auto-sales/
├── data/                    # Data files
│   ├── raw/                 # Raw data files
│   └── processed/           # Processed and cleaned data
├── notebooks/               # Jupyter notebooks for exploration and analysis
│   ├── 01_exploration.ipynb
│   └── 02_model_baseline.ipynb
├── src/                     # Source code
│   ├── data_ingest.py
│   ├── data_cleaning.py
│   ├── features.py
│   ├── models.py
│   ├── evaluate.py
│   ├── visualize.py
│   └── app.py
├── models/                  # Trained model artifacts
├── reports/                 # Generated reports and visualizations
│   └── figures/
├── requirements.txt         # Python dependencies
└── INSTALL_CHECK.txt        # Installation verification
```

## Setup Instructions

1. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   .\venv\Scripts\activate  # On Windows
   source venv/bin/activate   # On Unix/macOS
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Place your dataset in `data/raw/`

4. Run the data processing pipeline:
   ```bash
   python -m src.data_ingest
   python -m src.data_cleaning
   python -m src.features
   ```

5. Train the model:
   ```bash
   python -m src.models
   ```

6. Run the demo app:
   ```bash
   streamlit run src/app.py
   ```
