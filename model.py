import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error
import pickle
import os
import warnings
warnings.filterwarnings("ignore")

MODEL_PATH = 'sarima_model.pkl'
DATA_PATH = 'dataset/transport_data.csv'

def mean_absolute_percentage_error(y_true, y_pred): 
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    # Avoid division by zero
    non_zero_idx = y_true != 0
    if len(y_true[non_zero_idx]) == 0:
        return 0.0
    return np.mean(np.abs((y_true[non_zero_idx] - y_pred[non_zero_idx]) / y_true[non_zero_idx])) * 100

def load_and_preprocess_data(filepath=DATA_PATH):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at {filepath}. Please generate it first.")
        
    df = pd.read_csv(filepath)
    df['datetime'] = pd.to_datetime(df['datetime'])
    df.set_index('datetime', inplace=True)
    df = df.sort_index()
    
    # Ensure frequency is hourly
    df = df.asfreq('H')
    df['passenger_count'] = df['passenger_count'].fillna(method='ffill')
    return df

def train_model(df, force_retrain=False):
    if os.path.exists(MODEL_PATH) and not force_retrain:
        print("Loading existing model...")
        with open(MODEL_PATH, 'rb') as f:
            model_wrapper = pickle.load(f)
            return model_wrapper['model'], model_wrapper['metrics']
            
    print("Training SARIMA model... (This might take a few minutes)")
    
    # Use the last 30 days of data for faster training, SARIMA on 20k rows takes too long
    # 30 days * 24 hours = 720 rows
    ts_data = df['passenger_count'].tail(720)
    
    # Train-test split (80-20)
    train_size = int(len(ts_data) * 0.8)
    train, test = ts_data[:train_size], ts_data[train_size:]
    
    # Define SARIMA parameters
    # p, d, q = 1, 1, 1 (non-seasonal)
    # P, D, Q, s = 1, 1, 1, 24 (seasonal, daily cycle)
    model = SARIMAX(train, order=(1, 1, 1), seasonal_order=(1, 1, 1, 24))
    fitted_model = model.fit(disp=False)
    
    # Predict on test set
    predictions = fitted_model.predict(start=len(train), end=len(train)+len(test)-1, dynamic=False)
    
    # Calculate metrics
    mae = mean_absolute_error(test, predictions)
    rmse = np.sqrt(mean_squared_error(test, predictions))
    mape = mean_absolute_percentage_error(test, predictions)
    
    metrics = {
        'mae': round(mae, 2),
        'rmse': round(rmse, 2),
        'mape': round(mape, 2)
    }
    
    print(f"Model trained! MAE: {metrics['mae']}, RMSE: {metrics['rmse']}, MAPE: {metrics['mape']}%")
    
    # Save the model
    model_wrapper = {
        'model': fitted_model,
        'metrics': metrics,
        'last_date': ts_data.index[-1]
    }
    
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model_wrapper, f)
        
    return fitted_model, metrics

def predict_future(steps=24):
    """Predict future demand for the given number of hours."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Model not trained yet.")
        
    with open(MODEL_PATH, 'rb') as f:
        model_wrapper = pickle.load(f)
        
    model = model_wrapper['model']
    
    # Forecast future steps
    forecast = model.forecast(steps=steps)
    return forecast

def get_demand_category(predicted_value):
    """Categorize demand into Low, Medium, Peak."""
    if predicted_value < 3500:
        return "Low Demand"
    elif predicted_value < 5000:
        return "Medium Demand"
    else:
        return "Peak Demand"
