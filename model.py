import pandas as pd
import numpy as np
import pickle
import os
from pathlib import Path
from xgboost import XGBRegressor

import preprocessing as pp
import utils

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / '.transit-model-v2.pkl'
DATA_PATH = ROOT / 'dataset' / 'transport_data.csv'

def load_and_preprocess_data(filepath=DATA_PATH):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at {filepath}. Please generate it first.")
        
    df = pd.read_csv(filepath)
    df['datetime'] = pd.to_datetime(df['datetime']).dt.floor('h')
    df.set_index('datetime', inplace=True)
    df = df.sort_index()
    
    # Ensure frequency is hourly
    if df.index.has_duplicates:
        raise ValueError("Expected one observation per hour.")
    if df.empty or df['passenger_count'].lt(0).any():
        raise ValueError("Passenger counts must be nonnegative and the dataset nonempty.")
    df = df.asfreq('h')
    df['passenger_count'] = df['passenger_count'].ffill()
    
    # Run the advanced preprocessing pipeline
    df = pp.preprocess_pipeline(df)
    
    return df

def make_model():
    return XGBRegressor(
        n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.8,
        colsample_bytree=0.8, objective='reg:squarederror', random_state=42,
        n_jobs=2,
    )


def train_model(df, force_retrain=False):
    # Only load the local cache produced by this code. Never use the legacy pickle.
    model_path = Path(MODEL_PATH)
    if model_path.exists() and not force_retrain:
        with model_path.open('rb') as f:
            wrapper = pickle.load(f)
        return wrapper['model'], wrapper['metrics'], wrapper

    X, y = pp.prepare_features(df)
    train_size = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
    y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]
    model = make_model()
    model.fit(X_train, y_train)
    actuals = pp.inverse_log_transform(y_test)
    preds = np.maximum(0, pp.inverse_log_transform(model.predict(X_test)))
    residuals = actuals - preds
    metrics = utils.calculate_metrics(actuals, preds)

    # The dashboard metrics above are one-step; this refit powers live forecasts.
    model.fit(X, y)
    wrapper = {
        'model': model,
        'metrics': metrics,
        'residuals': residuals.tolist(),
        'residual_dates': X_test.index.strftime('%Y-%m-%d %H:%M:%S').tolist(),
        'last_date': df.index[-1],
        'history': df['passenger_count_log'].tail(48).tolist(),
    }
    temp_path = model_path.with_suffix('.tmp')
    with temp_path.open('wb') as f:
        pickle.dump(wrapper, f)
    temp_path.replace(model_path)
    return model, metrics, wrapper


def predict_future(steps=6):
    """Load the locally trained model and forecast recursively."""
    with open(MODEL_PATH, 'rb') as f:
        wrapper = pickle.load(f)
    return forecast_from(wrapper['model'], wrapper['last_date'], wrapper['history'], steps)


def forecast_from(model, last_date, history, steps):
    """Forecast without reading observations after the forecast origin."""
    if not 1 <= steps <= 24:
        raise ValueError("Forecast horizon must be between 1 and 24 hours.")
    history = list(history)
    if len(history) < 24:
        raise ValueError("At least 24 hourly observations are required.")
    forecast_log = []
    
    # Recursive forecasting to populate lags dynamically
    for i in range(1, steps + 1):
        target_date = last_date + pd.Timedelta(hours=i)
        
        # Build deterministic features
        hour = target_date.hour
        dayofweek = target_date.dayofweek
        
        row = {
            'hour': hour,
            'dayofweek': dayofweek,
            'month': target_date.month,
            'day': target_date.day,
            'weekofyear': target_date.isocalendar().week,
            'is_weekend': 1 if dayofweek >= 5 else 0,
            'morning_peak': 1 if hour in [7, 8, 9] else 0,
            'evening_peak': 1 if hour in [17, 18, 19] else 0,
            'lag_1': history[-1],
            'lag_2': history[-2],
            'lag_24': history[-24],
            'rolling_mean_3': np.mean(history[-3:]),
            'rolling_std_3': np.std(history[-3:], ddof=1)
        }
        
        X_future = pd.DataFrame([row])
        # Ensure column order matches training
        X_future = X_future[pp.get_feature_names()]
        
        pred_log = model.predict(X_future)[0]
        forecast_log.append(pred_log)
        
        # Append to history for the next recursive step
        history.append(pred_log)
    
    # Revert log transform to get actual passenger counts
    forecast = np.maximum(0, pp.inverse_log_transform(np.array(forecast_log)))
    
    future_dates = [last_date + pd.Timedelta(hours=i) for i in range(1, steps + 1)]
    return pd.Series(forecast, index=future_dates)
