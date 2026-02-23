import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings("ignore")

def train_test_split(data, test_weeks=12):
    train = data[:-test_weeks]
    test = data[-test_weeks:]
    return train, test

def run_arima(train, test):
    print("Running ARIMA...")
    # Simple ARIMA configuration (can be optimized with auto_arima)
    model = ARIMA(train, order=(5, 1, 0))
    model_fit = model.fit()
    forecast = model_fit.forecast(steps=len(test))
    return forecast

def run_prophet(train, test):
    print("Running Prophet...")
    # Prepare data for Prophet
    df_prophet = train.reset_index().rename(columns={'Date': 'ds', 'Order_Demand': 'y'})
    
    model = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
    model.fit(df_prophet)
    
    future = model.make_future_dataframe(periods=len(test), freq='W')
    forecast_df = model.predict(future)
    
    forecast = forecast_df['yhat'].values[-len(test):]
    return forecast

def evaluate_models(test, arima_pred, prophet_pred):
    metrics = {}
    actual = test['Order_Demand']
    
    for name, pred in [('ARIMA', arima_pred), ('Prophet', prophet_pred)]:
        mae = mean_absolute_error(actual, pred)
        rmse = np.sqrt(mean_squared_error(actual, pred))
        wape = (np.sum(np.abs(actual - pred)) / np.sum(actual)) * 100
        metrics[name] = {'MAE': mae, 'RMSE': rmse, 'WAPE': wape}
        print(f"{name} - MAE: {mae:.2f}, RMSE: {rmse:.2f}, WAPE: {wape:.2f}%")
    
    return metrics

if __name__ == "__main__":
    from preprocess import load_and_clean_data, aggregate_data
    
    df = load_and_clean_data('historical_demand.csv')
    daily, weekly = aggregate_data(df)
    
    train, test = train_test_split(weekly)
    
    arima_pred = run_arima(train, test)
    prophet_pred = run_prophet(train, test)
    
    metrics = evaluate_models(test, arima_pred, prophet_pred)
    
    # Plot results
    plt.figure(figsize=(15, 7))
    plt.plot(train.index, train['Order_Demand'], label='Training Data', color='gray', alpha=0.5)
    plt.plot(test.index, test['Order_Demand'], label='Actual Demand', color='black', linewidth=2)
    plt.plot(test.index, arima_pred, label='ARIMA Forecast', linestyle='--', marker='o')
    plt.plot(test.index, prophet_pred, label='Prophet Forecast', linestyle='--', marker='s')
    plt.title('Demand Forecasting: ARIMA vs Prophet', fontsize=16)
    plt.xlabel('Date')
    plt.ylabel('Demand')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('forecast_comparison.png')
    print("Forecast comparison plot saved as forecast_comparison.png")
