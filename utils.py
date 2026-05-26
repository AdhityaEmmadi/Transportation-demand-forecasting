import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def calculate_metrics(y_true, y_pred):
    """Calculate and return dictionary of ML evaluation metrics."""
    # Ensure they are numpy arrays
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    
    # Avoid division by zero for MAPE
    non_zero_idx = y_true != 0
    if len(y_true[non_zero_idx]) == 0:
        mape = 0.0
    else:
        mape = np.mean(np.abs((y_true[non_zero_idx] - y_pred[non_zero_idx]) / y_true[non_zero_idx])) * 100
        
    return {
        'mae': round(mae, 2),
        'rmse': round(rmse, 2),
        'mape': round(mape, 2),
        'r2': round(r2, 4)
    }

def get_demand_category(predicted_value):
    """Categorize demand into Low, Medium, Peak based on expected volume."""
    # Adjusted thresholds based on standard 3500 base demand
    if predicted_value < 3500:
        return "Low Demand"
    elif predicted_value < 5000:
        return "Medium Demand"
    else:
        return "Peak Demand"

def generate_insights(df, latest_forecast):
    """Generate textual interpretation insights for the dashboard."""
    insights = []
    
    # Demand trend
    if latest_forecast > df['passenger_count'].iloc[-1]:
        insights.append("The demand trend is expected to rise in the next hour.")
    else:
        insights.append("The demand is expected to drop in the next hour.")
        
    # Peak proximity
    current_hour = df.index[-1].hour
    if current_hour in [6, 7, 16, 17]:
        insights.append("Approaching peak hours. Expect crowding.")
    elif current_hour in [8, 9, 18, 19]:
        insights.append("Currently in peak rush hours.")
        
    return insights
