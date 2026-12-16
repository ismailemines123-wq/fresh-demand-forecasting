# Fresh-Product Demand Forecasting under Stockouts

Analytics Edge project – EMINES, UM6P (Dec 2025).

## Problem
When a product is out of stock, observed sales underestimate real demand (censored demand). The goal is to forecast the true demand for fresh products and spot the signals that come before a stockout.

## Data
Hourly sales of **865 products** in **311 stores**, with promotions and weather data.

## Approach
- Data preparation and feature engineering with pandas
- Comparison of four models: **LightGBM, XGBoost, Random Forest, MLP** (scikit-learn)
- Analysis of stockout precursors: demand level, promotions, weather

## Results
- Best model: **R² = 0.92**
- Main drivers of stockouts identified to help store replenishment decisions

## Files
- `Projet_Analytics_light.ipynb` – full notebook (data, models, evaluation; embedded charts removed to keep it light)
- `projet_analytics.py` – same code as a Python script
- `Analytics edge.pdf` – project presentation
