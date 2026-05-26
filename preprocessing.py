import pandas as pd
import numpy as np

def remove_outliers_iqr(df, column='passenger_count'):
    """Detect and remove extreme outliers using the IQR method."""
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    
    return df[(df[column] >= lower) & (df[column] <= upper)]

def apply_smoothing(df, column='passenger_count', window=3):
    """Apply rolling average smoothing to reduce noisy fluctuations."""
    df[column] = df[column].rolling(window=window).mean()
    df.dropna(inplace=True)
    return df

def log_transform(df, column='passenger_count'):
    """Apply log transformation to stabilize variance."""
    df[f'{column}_log'] = np.log1p(df[column])
    return df

def inverse_log_transform(series):
    """Revert log transformation using expm1."""
    return np.expm1(series)

def create_advanced_features(df):
    """Extract and build advanced features for deeper insights."""
    # Ensure index is datetime
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
        
    df['hour'] = df.index.hour
    df['dayofweek'] = df.index.dayofweek
    df['month'] = df.index.month
    df['day'] = df.index.day
    df['weekofyear'] = df.index.isocalendar().week.astype(int)
    
    # 1 for weekends
    df['is_weekend'] = df['dayofweek'].apply(lambda x: 1 if x >= 5 else 0)
    
    # Separate peaks
    df['morning_peak'] = df['hour'].apply(lambda x: 1 if x in [7, 8, 9] else 0)
    df['evening_peak'] = df['hour'].apply(lambda x: 1 if x in [17, 18, 19] else 0)
    
    # Add lag features (on the log-transformed target)
    if 'passenger_count_log' in df.columns:
        df['lag_1'] = df['passenger_count_log'].shift(1)
        df['lag_2'] = df['passenger_count_log'].shift(2)
        df['lag_24'] = df['passenger_count_log'].shift(24)
        
        # Rolling stats
        df['rolling_mean_3'] = df['passenger_count_log'].shift(1).rolling(window=3).mean()
        df['rolling_std_3'] = df['passenger_count_log'].shift(1).rolling(window=3).std()
    else:
        # These will be dynamically populated during recursive forecasting
        for col in ['lag_1', 'lag_2', 'lag_24', 'rolling_mean_3', 'rolling_std_3']:
            if col not in df.columns:
                df[col] = 0.0
                
    return df

def preprocess_pipeline(df):
    """Runs the entire preprocessing pipeline and returns cleaned data."""
    df = remove_outliers_iqr(df)
    df = apply_smoothing(df)
    df = log_transform(df)
    df = create_advanced_features(df)
    # Drop rows with NaN from lags/rolling
    df.dropna(inplace=True)
    return df

def get_feature_names():
    return [
        'hour', 'dayofweek', 'month', 'day', 'weekofyear', 
        'is_weekend', 'morning_peak', 'evening_peak',
        'lag_1', 'lag_2', 'lag_24', 'rolling_mean_3', 'rolling_std_3'
    ]

def prepare_features(df):
    """Returns X (features) and y (target if available)."""
    X = df[get_feature_names()]
    y = df['passenger_count_log'] if 'passenger_count_log' in df.columns else None
    return X, y
