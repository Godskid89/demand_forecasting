# Service Parts Demand Forecasting & Inventory Optimization

This project demonstrates a data-driven approach to predicting demand for service parts and optimizing inventory levels using time-series forecasting and simulation.

## Features
- **Data Preprocessing**: Cleaning and aggregating historical demand data.
- **Demand Forecasting**: Comparative analysis using **ARIMA** and **Prophet** models.
- **Inventory Optimization**: Calculation of Safety Stock and Reorder Points (ROP) to achieve target service levels.
- **Visualization**: Comprehensive charts for demand trends, forecast accuracy, and inventory levels.

## Models
- **Prophet**: Achieved a WAPE (Weighted Absolute Percentage Error) of ~13%.
- **ARIMA**: Baseline statistical model.

## Project Structure
- `preprocess.py`: Data cleaning and generation logic.
- `forecast.py`: Implementation of forecasting models and evaluation.
- `inventory.py`: Simulation for inventory optimization.
- `forecasting_and_inventory_with_outputs.ipynb`: Complete walkthrough with code and visualizations.

## How to Run
1. Install dependencies:
   ```bash
   pip install pandas numpy matplotlib seaborn statsmodels prophet nbformat
   ```
2. Run the full pipeline via the notebook:
   `forecasting_and_inventory_with_outputs.ipynb`
