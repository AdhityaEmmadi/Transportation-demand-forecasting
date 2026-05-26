import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta

def generate_dataset(num_rows=20000, output_dir='dataset', filename='transport_data.csv'):
    print(f"Generating synthetic dataset with {num_rows} rows...")
    
    # Create directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    filepath = os.path.join(output_dir, filename)
    
    # Start date 3 years ago
    start_date = datetime.now() - timedelta(hours=num_rows)
    
    dates = [start_date + timedelta(hours=i) for i in range(num_rows)]
    
    # Base demand
    base_demand = 3500
    
    # Generate passenger counts with seasonality and trend
    np.random.seed(42)
    passenger_counts = []
    
    for d in dates:
        # Time of day effect (peak hours: 7-9 AM, 5-7 PM)
        hour = d.hour
        hour_effect = 0
        if 7 <= hour <= 9:
            hour_effect = 1500  # Morning peak
        elif 17 <= hour <= 19:
            hour_effect = 1800  # Evening peak
        elif 0 <= hour <= 5:
            hour_effect = -400  # Night low
        else:
            hour_effect = 300   # Regular day
            
        # Day of week effect (weekend drop)
        day = d.weekday()
        if day >= 5: # Saturday or Sunday
            day_effect = -600
        else:
            day_effect = 200
            
        # Month effect (summer increase, winter decrease)
        month = d.month
        month_effect = np.sin((month / 12) * 2 * np.pi) * 200
        
        # Trend over time (slight increase over years)
        trend = (d - start_date).days * 0.5
        
        # Noise
        noise = np.random.normal(0, 5)
        
        count = max(0, base_demand + hour_effect + day_effect + month_effect + trend + noise)
        passenger_counts.append(int(count))
        
    df = pd.DataFrame({
        'datetime': dates,
        'passenger_count': passenger_counts
    })
    
    # Extract some useful features for the dataset to make it look realistic
    df['hour'] = df['datetime'].dt.hour
    df['day_of_week'] = df['datetime'].dt.dayofweek
    df['is_weekend'] = df['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)
    df['month'] = df['datetime'].dt.month
    
    # Add some weather data just to make the CSV look more complete (even if SARIMA is univariate)
    weather_conditions = ['Sunny', 'Cloudy', 'Rainy', 'Snow']
    weather_probs = [0.5, 0.3, 0.15, 0.05]
    df['weather'] = np.random.choice(weather_conditions, size=num_rows, p=weather_probs)
    
    df.to_csv(filepath, index=False)
    print(f"Dataset generated successfully at {filepath}")
    
    # Delete the old trained model if it exists to force a retrain
    if os.path.exists('xgboost_model.pkl'):
        os.remove('xgboost_model.pkl')
        print("Old XGBoost model deleted. It will be retrained on the next run.")
        
    return df

if __name__ == "__main__":
    generate_dataset()
