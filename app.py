from flask import Flask, render_template, request, jsonify
import pandas as pd
import json
import plotly
import plotly.express as px
import plotly.graph_objects as go
from datetime import timedelta

# Import our custom ML modules
import model as ml_model
import utils

app = Flask(__name__)

# Global variables to store model data
df = None
metrics = None
model_wrapper = None

@app.before_request
def initialize():
    global df, metrics, model_wrapper
    if df is None:
        try:
            # Load and preprocess dataset (includes log transform, smoothing, etc)
            prepared = ml_model.load_and_preprocess_data()
            _, metrics, model_wrapper = ml_model.train_model(prepared)
            df = prepared
        except Exception as e:
            print(f"Initialization error: {e}")

@app.route('/')
def dashboard():
    # If initialization failed (e.g. no dataset generated yet)
    if df is None:
        return render_template('error.html', message='Could not initialize the forecasting model. Check the server log.'), 503
    
    # Generate Plotly plots
    
    # 1. Historical Demand Over Time (Last 14 days)
    last_14_days = df.tail(14 * 24)
    fig_hist = px.line(last_14_days, y='passenger_count', title='Passenger Demand (Smoothed, Last 14 Days)', 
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
    
    # 3. Residual Error Plot
    try:
        if isinstance(model_wrapper, dict) and 'residuals' in model_wrapper:
            res_dates = model_wrapper['residual_dates']
            res_vals = model_wrapper['residuals']
            fig_resid = px.scatter(x=res_dates, y=res_vals, title="One-step residuals (chronological holdout)",
                                   labels={'x': 'Date/Time', 'y': 'Error (Actual - Predicted)'},
                                   color_discrete_sequence=['#ef4444'])
            fig_resid.add_hline(y=0, line_dash="dash", line_color="white")
            fig_resid.update_layout(template="plotly_dark", margin=dict(l=20, r=20, t=40, b=20))
            plot_resid_json = json.dumps(fig_resid, cls=plotly.utils.PlotlyJSONEncoder)
        else:
            plot_resid_json = None
    except Exception as e:
        print(f"Error generating residual plot: {e}")
        plot_resid_json = None
        
    # 4. Future Forecast Plot (Next 6 hours)
    try:
        # Default to a more stable 6-hour forecast
        horizon = 6
        forecast = ml_model.predict_future(steps=horizon)
        last_date = df.index[-1]
        forecast_dates = [last_date + timedelta(hours=i) for i in range(1, horizon + 1)]
        
        fig_forecast = go.Figure()
        
        # Add actual last 24h
        last_24h = df.tail(24)
        fig_forecast.add_trace(go.Scatter(x=last_24h.index, y=last_24h['passenger_count'], mode='lines', name='Actual'))
        
        # Add predicted next 6h
        fig_forecast.add_trace(go.Scatter(x=forecast_dates, y=forecast, mode='lines', name='Forecast (6h)', line=dict(dash='dash', color='orange')))
        
        fig_forecast.update_layout(title='Stable Short-Term Forecast vs Actual', template="plotly_dark", margin=dict(l=20, r=20, t=40, b=20))
        plot_forecast_json = json.dumps(fig_forecast, cls=plotly.utils.PlotlyJSONEncoder)
        
        # Generate Textual Insights
        insights = utils.generate_insights(df, forecast.iloc[0])
    except Exception as e:
        print(f"Error generating forecast plot: {e}")
        plot_forecast_json = None
        insights = ["Unable to generate insights at this time."]

    return render_template('index.html', 
                           metrics=metrics, 
                           plot_hist_json=plot_hist_json,
                           plot_seasonal_json=plot_seasonal_json,
                           plot_forecast_json=plot_forecast_json,
                           plot_resid_json=plot_resid_json,
                           last_date=df.index[-1].strftime('%Y-%m-%d %H:%M:%S'),
                           total_rows=len(df),
                           insights=insights)

@app.route('/predict', methods=['POST'])
def predict_demand():
    if df is None:
        return jsonify(error='Forecasting model is unavailable.'), 503
    data = request.get_json(silent=True)
    value = data.get('datetime') if isinstance(data, dict) else None
    if not isinstance(value, str):
        return jsonify(error='Provide a dataset-local date and time.'), 400
    try:
        target_datetime = pd.Timestamp(value)
        if pd.isna(target_datetime) or target_datetime.tzinfo is not None:
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        return jsonify(error='Provide a valid date and time without a timezone offset.'), 400

    delta = target_datetime - df.index[-1]
    if delta < pd.Timedelta(hours=1) or delta > pd.Timedelta(hours=24) or delta % pd.Timedelta(hours=1):
        return jsonify(error='Select a whole hour from 1 to 24 hours after the latest observation.'), 400
    try:
        forecasts = ml_model.predict_future(steps=int(delta / pd.Timedelta(hours=1)))
        pred_value = round(float(forecasts.iloc[-1]))
        return jsonify(
            predicted_value=pred_value,
            demand_status=utils.get_demand_category(pred_value),
            target_datetime=target_datetime.strftime('%Y-%m-%d %H:%M:%S'),
        )
    except Exception:
        app.logger.exception('Forecast failed')
        return jsonify(error='Forecast failed.'), 500

if __name__ == '__main__':
    app.run()
