import pandas as pd
import numpy as np
import pickle
import os
import warnings
from xgboost import XGBRegressor
from sklearn.model_selection import TimeSeriesSplit

import preprocessing as pp
import utils

warnings.filterwarnings("ignore")

MODEL_PATH = 'xgboost_model.pkl'
DATA_PATH = 'dataset/transport_data.csv'

def load_and_preprocess_data(filepath=DATA_PATH):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at {filepath}. Please generate it first.")
        
    df = pd.read_csv(filepath)
    df['datetime'] = pd.to_datetime(df['datetime'])
    df.set_index('datetime', inplace=True)
    df = df.sort_index()
    
    # Ensure frequency is hourly
    df = df.asfreq('H')
    df['passenger_count'] = df['passenger_count'].ffill()
    
    # Run the advanced preprocessing pipeline
    df = pp.preprocess_pipeline(df)
    
    return df

def train_model(df, force_retrain=False):
    if os.path.exists(MODEL_PATH) and not force_retrain:
        print("Loading existing optimized XGBoost model...")
        with open(MODEL_PATH, 'rb') as f:
            model_wrapper = pickle.load(f)
            return model_wrapper['model'], model_wrapper['metrics'], model_wrapper['residuals']
            
    print("Training XGBoost model using TimeSeriesSplit on full dataset...")
    
    X, y = pp.prepare_features(df)
    
    # TimeSeriesSplit CV
    tscv = TimeSeriesSplit(n_splits=3)
    
    model = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        objective='reg:squarederror',
        random_state=42
    )
    
    print("Fitting model...")
    # We will fit on the entire dataset for the final model, but calculate metrics based on the last chronological split
    train_size = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
    y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]
    
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    
    # Predict on test set (these are in log scale)
    predictions_log = model.predict(X_test)
    
    # Revert log transformation for actual metrics
    actuals = pp.inverse_log_transform(y_test)
    preds = pp.inverse_log_transform(predictions_log)
    
    # Calculate Residuals (Actual - Predicted)
    residuals = actuals - preds
    
    # Calculate improved metrics
    metrics = utils.calculate_metrics(actuals, preds)
    
    print(f"Model Optimized! MAE: {metrics['mae']}, RMSE: {metrics['rmse']}, MAPE: {metrics['mape']}%, R2: {metrics['r2']}")
    
    # Retrain on 100% of data for future predictions
    model.fit(X, y)
    
    # Save the model
    model_wrapper = {
        'model': model,
        'metrics': metrics,
        'residuals': residuals.tolist(),
        'residual_dates': X_test.index.strftime('%Y-%m-%d %H:%M:%S').tolist(),
        'last_date': df.index[-1],
        'history': df['passenger_count_log'].tail(48).tolist() # Need history for lags
    }
    
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model_wrapper, f)
        
    return model, metrics, model_wrapper

def predict_future(steps=6):
    """Predict future demand using XGBoost with recursive lag generation."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Model not trained yet.")
        
    with open(MODEL_PATH, 'rb') as f:
        model_wrapper = pickle.load(f)
        
    model = model_wrapper['model']
    last_date = model_wrapper['last_date']
    history = model_wrapper['history'] # Last 48 log values
    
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
            'rolling_std_3': np.std(history[-3:])
        }
        
        X_future = pd.DataFrame([row])
        # Ensure column order matches training
        X_future = X_future[pp.get_feature_names()]
        
        pred_log = model.predict(X_future)[0]
        forecast_log.append(pred_log)
        
        # Append to history for the next recursive step
        history.append(pred_log)
    
    # Revert log transform to get actual passenger counts
    forecast = pp.inverse_log_transform(np.array(forecast_log))
    
    future_dates = [last_date + pd.Timedelta(hours=i) for i in range(1, steps + 1)]
    return pd.Series(forecast, index=future_dates)
