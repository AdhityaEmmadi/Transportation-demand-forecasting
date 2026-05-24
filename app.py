from flask import Flask, render_template, request, jsonify
import pandas as pd
import json
import plotly
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import os
from werkzeug.utils import secure_filename

# Import our custom ML module
import model as ml_model

app = Flask(__name__)

# Global variables to store model data
df = None
metrics = None

@app.before_request
def initialize():
    global df, metrics
    if df is None:
        try:
            # Load dataset
            df = ml_model.load_and_preprocess_data()
            # Ensure model is trained and get metrics
            _, metrics = ml_model.train_model(df)
        except Exception as e:
            print(f"Initialization error: {e}")

@app.route('/')
def dashboard():
    # If initialization failed (e.g. no dataset generated yet)
    if df is None:
        return render_template('error.html', message="Dataset not found. Please run generate_dataset.py first.")
    
    # Generate Plotly plots
    
    # 1. Historical Demand Over Time (Last 14 days)
    last_14_days = df.tail(14 * 24)
    fig_hist = px.line(last_14_days, y='passenger_count', title='Passenger Demand (Last 14 Days)', 
                       labels={'datetime': 'Date/Time', 'passenger_count': 'Passengers'})
    fig_hist.update_layout(template="plotly_dark", margin=dict(l=20, r=20, t=40, b=20))
    plot_hist_json = json.dumps(fig_hist, cls=plotly.utils.PlotlyJSONEncoder)
    
    # 2. Daily Seasonality (Average demand by hour)
    hourly_avg = df.groupby(df.index.hour)['passenger_count'].mean().reset_index()
    fig_seasonal = px.bar(hourly_avg, x='datetime', y='passenger_count', title='Average Demand by Hour of Day',
                          labels={'datetime': 'Hour of Day (0-23)', 'passenger_count': 'Average Passengers'},
                          color='passenger_count', color_continuous_scale=px.colors.sequential.Viridis)
    fig_seasonal.update_layout(template="plotly_dark", margin=dict(l=20, r=20, t=40, b=20))
    plot_seasonal_json = json.dumps(fig_seasonal, cls=plotly.utils.PlotlyJSONEncoder)
    
    # 3. Future Forecast Plot (Next 24 hours)
    try:
        forecast = ml_model.predict_future(steps=24)
        last_date = df.index[-1]
        forecast_dates = [last_date + timedelta(hours=i) for i in range(1, 25)]
        
        fig_forecast = go.Figure()
        
        # Add actual last 24h
        last_24h = df.tail(24)
        fig_forecast.add_trace(go.Scatter(x=last_24h.index, y=last_24h['passenger_count'], mode='lines', name='Actual'))
        
        # Add predicted next 24h
        fig_forecast.add_trace(go.Scatter(x=forecast_dates, y=forecast, mode='lines', name='Predicted', line=dict(dash='dash', color='orange')))
        
        fig_forecast.update_layout(title='24-Hour Forecast vs Actual', template="plotly_dark", margin=dict(l=20, r=20, t=40, b=20))
        plot_forecast_json = json.dumps(fig_forecast, cls=plotly.utils.PlotlyJSONEncoder)
    except Exception as e:
        print(f"Error generating forecast plot: {e}")
        plot_forecast_json = None

    return render_template('index.html', 
                           metrics=metrics, 
                           plot_hist_json=plot_hist_json,
                           plot_seasonal_json=plot_seasonal_json,
                           plot_forecast_json=plot_forecast_json,
                           last_date=df.index[-1].strftime('%Y-%m-%d %H:%M:%S'),
                           total_rows=len(df))

@app.route('/predict', methods=['POST'])
def predict_demand():
    try:
        data = request.get_json()
        target_datetime_str = data.get('datetime')
        
        target_datetime = pd.to_datetime(target_datetime_str)
        last_date = df.index[-1]
        
        if target_datetime <= last_date:
            return jsonify({'error': 'Please select a future date and time.'}), 400
            
        # Calculate how many hours ahead to predict
        hours_diff = int((target_datetime - last_date).total_seconds() / 3600)
        
        if hours_diff > 720:
            return jsonify({'error': 'Prediction horizon too far. Max allowed is 30 days.'}), 400
            
        # Get forecast
        forecasts = ml_model.predict_future(steps=hours_diff)
        
        # We want the last predicted value
        pred_value = int(forecasts.iloc[-1])
        demand_status = ml_model.get_demand_category(pred_value)
        
        return jsonify({
            'predicted_value': pred_value,
            'demand_status': demand_status,
            'target_datetime': target_datetime.strftime('%Y-%m-%d %H:%M:%S')
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/upload', methods=['POST'])
def upload_dataset():
    global df, metrics
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file part provided.'}), 400
            
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No selected file.'}), 400
            
        if file and file.filename.endswith('.csv'):
            # Save the file
            dataset_dir = 'dataset'
            if not os.path.exists(dataset_dir):
                os.makedirs(dataset_dir)
                
            filepath = os.path.join(dataset_dir, 'transport_data.csv')
            file.save(filepath)
            
            # Retrain model on new dataset
            print("Loading new dataset and retraining model...")
            df = ml_model.load_and_preprocess_data(filepath)
            _, metrics = ml_model.train_model(df, force_retrain=True)
            
            return jsonify({'success': 'Dataset uploaded and model retrained successfully!'})
        else:
            return jsonify({'error': 'Invalid file format. Please upload a CSV file.'}), 400
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)
