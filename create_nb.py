import nbformat as nbf

def create_notebook():
    nb = nbf.v4.new_notebook()
    
    # Title and Introduction
    text_intro = """# Service Parts Demand Forecasting & Inventory Optimization
This notebook demonstrates a complete end-to-end pipeline for:
1. **Data Acquisition**: Generating and cleaning historical demand data.
2. **Demand Forecasting**: Implementing ARIMA and Prophet models to predict future demand.
3. **Inventory Optimization**: Calculating Safety Stock and Reorder Points (ROP) to minimize stockouts."""
    
    # Data Generation and Preprocessing
    code_data = """import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from preprocess import load_and_clean_data, aggregate_data

# Generate/Load and Clean Data
df = load_and_clean_data('historical_demand.csv')
daily, weekly = aggregate_data(df)

print(f"Total records: {len(df)}")
df.head()"""

    code_eda = """# Exploratory Data Analysis
plt.figure(figsize=(15, 6))
plt.plot(weekly.index, weekly['Order_Demand'], label='Weekly Demand', color='#2ecc71')
plt.title('Aggregate Weekly Demand Over Time', fontsize=16)
plt.xlabel('Date')
plt.ylabel('Demand Units')
plt.grid(True, alpha=0.3)
plt.legend()
plt.show()"""

    # Forecasting
    text_forecasting = "## 2. Demand Forecasting\nWe compare **ARIMA** (statistically driven) and **Prophet** (seasonality-aware) models."
    
    code_forecasting = """from forecast import run_arima, run_prophet, train_test_split, evaluate_models

train, test = train_test_split(weekly)

arima_pred = run_arima(train, test)
prophet_pred = run_prophet(train, test)

metrics = evaluate_models(test, arima_pred, prophet_pred)

# Plot Forecast Comparison
plt.figure(figsize=(15, 7))
plt.plot(train.index, train['Order_Demand'], label='Training Data', color='gray', alpha=0.5)
plt.plot(test.index, test['Order_Demand'], label='Actual Demand', color='black', linewidth=2)
plt.plot(test.index, arima_pred, label='ARIMA Forecast', linestyle='--')
plt.plot(test.index, prophet_pred, label='Prophet Forecast', linestyle='--')
plt.title('Demand Forecasting: ARIMA vs Prophet', fontsize=16)
plt.legend()
plt.show()"""

    # Inventory Optimization
    text_inventory = "## 3. Inventory Optimization\nBased on the Prophet forecast (best performing), we calculate the optimal **Reorder Point (ROP)**."
    
    code_inventory = """from inventory import simulate_inventory

# Run simulation with lower initial stock to demonstrate safety stock impact
inventory_levels, reduction = simulate_inventory(prophet_pred, test['Order_Demand'].values, service_level=0.95)

plt.figure(figsize=(15, 6))
plt.plot(inventory_levels, label='Inventory Level', color='#3498db')
plt.axhline(y=0, color='r', linestyle='--', label='Stockout')
plt.title('Inventory Simulation: Optimized Strategy', fontsize=16)
plt.ylabel('Units')
plt.legend()
plt.show()"""

    nb['cells'] = [
        nbf.v4.new_markdown_cell(text_intro),
        nbf.v4.new_code_cell(code_data),
        nbf.v4.new_code_cell(code_eda),
        nbf.v4.new_markdown_cell(text_forecasting),
        nbf.v4.new_code_cell(code_forecasting),
        nbf.v4.new_markdown_cell(text_inventory),
        nbf.v4.new_code_cell(code_inventory)
    ]
    
    with open('forecasting_and_inventory.ipynb', 'w') as f:
        nbf.write(nb, f)
    print("Notebook created: forecasting_and_inventory.ipynb")

if __name__ == "__main__":
    create_notebook()
