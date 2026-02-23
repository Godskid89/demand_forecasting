import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def generate_synthetic_data(filepath):
    print("Generating synthetic demand data...")
    np.random.seed(42)
    dates = pd.date_range(start='2018-01-01', end='2022-12-31', freq='D')
    products = [f'Product_{i:04d}' for i in range(1, 11)] # 10 products
    warehouses = ['Whse_A', 'Whse_B', 'Whse_C']
    categories = ['Category_019', 'Category_005']
    
    data = []
    for date in dates:
        # Simulate demand for each product on some days
        for prod in products:
            if np.random.rand() > 0.7: # 30% chance of demand on any given day
                whse = np.random.choice(warehouses)
                cat = np.random.choice(categories)
                # Base demand + seasonality + trend + noise
                t = (date - dates[0]).days
                seasonality = 50 * np.sin(2 * np.pi * date.dayofyear / 365.25)
                trend = 0.05 * t
                noise = np.random.normal(0, 20)
                demand = max(10, int(100 + trend + seasonality + noise))
                data.append([prod, whse, cat, date, demand])
    
    df = pd.DataFrame(data, columns=['Product_Code', 'Warehouse', 'Product_Category', 'Date', 'Order_Demand'])
    df.to_csv(filepath, index=False)
    print(f"Synthetic data saved to {filepath}")
    return df

def load_and_clean_data(filepath):
    if not os.path.exists(filepath):
        df = generate_synthetic_data(filepath)
    else:
        print(f"Loading data from {filepath}...")
        df = pd.read_csv(filepath)
    
    # Check for missing values
    print("Initial missing values:\n", df.isnull().sum())
    
    # Drop rows with missing dates
    df.dropna(subset=['Date'], inplace=True)
    
    # Convert 'Date' to datetime
    df['Date'] = pd.to_datetime(df['Date'])
    
    # Clean 'Order_Demand' (handle strings if it's the real dataset)
    if df['Order_Demand'].dtype == object:
        df['Order_Demand'] = df['Order_Demand'].str.replace('(', '-', regex=False).str.replace(')', '', regex=False).str.replace(',', '', regex=False)
        df['Order_Demand'] = pd.to_numeric(df['Order_Demand'])
    
    # Filter out negative demand
    df = df[df['Order_Demand'] > 0]
    
    # Sort by date
    df = df.sort_values('Date')
    
    print("Cleaned data sample:\n", df.head())
    return df

import os

def aggregate_data(df):
    # Aggregate demand by date
    daily_demand = df.groupby('Date')['Order_Demand'].sum().to_frame()
    
    # Resample to weekly to reduce noise
    weekly_demand = daily_demand.resample('W').sum()
    
    return daily_demand, weekly_demand

if __name__ == "__main__":
    df = load_and_clean_data('historical_demand.csv')
    daily, weekly = aggregate_data(df)
    
    # Basic EDA Plot
    plt.figure(figsize=(15, 6))
    plt.plot(weekly.index, weekly['Order_Demand'], label='Weekly Demand', color='#2ecc71')
    plt.title('Aggregate Weekly Demand (Synthetic)', fontsize=16)
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Order Demand', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.savefig('eda_weekly_demand.png')
    print("EDA plot saved as eda_weekly_demand.png")
