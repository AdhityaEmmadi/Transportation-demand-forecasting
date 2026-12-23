from flask import Flask, render_template, request, jsonify
import pandas as pd
import json
from functools import lru_cache
import forecast_v2
import transit_core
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
    if request.endpoint not in {'dashboard', 'predict_demand'}:
        return
    if df is None:
        try:
            # Load and preprocess dataset (includes log transform, smoothing, etc)
            prepared = ml_model.load_and_preprocess_data()
            _, metrics, model_wrapper = ml_model.train_model(prepared)
            df = prepared
        except Exception as e:
            print(f"Initialization error: {e}")

@app.route('/legacy')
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

@lru_cache(maxsize=1)
def real_model():
    series = forecast_v2.load_data()
    regressor, report = forecast_v2.train_and_evaluate(series)
    return series, regressor, report


@app.get("/single-station")
def real_dashboard():
    series, regressor, report = real_model()
    projected = forecast_v2.forecast(series, regressor, report)
    recent = series.tail(168)
    chart = go.Figure()
    chart.add_trace(go.Scatter(x=recent.index, y=recent, mode="lines", name="Recorded estimate", line=dict(color="#38d9bb")))
    chart.add_trace(go.Scatter(x=projected.index, y=projected.lower, line=dict(width=0), showlegend=False))
    chart.add_trace(go.Scatter(x=projected.index, y=projected.upper, line=dict(width=0), fill="tonexty", fillcolor="rgba(93,190,255,.2)", name="90% nominal interval"))
    chart.add_trace(go.Scatter(x=projected.index, y=projected.forecast, name="Forecast", line=dict(color="#78baff",dash="dash")))
    chart.update_layout(template="plotly_dark", paper_bgcolor="#101d2e",plot_bgcolor="#101d2e",margin=dict(l=40,r=15,t=15,b=45),yaxis_title="Hourly riders",legend=dict(orientation="h"))
    return render_template("v2.html",report=report, chart=json.dumps(chart,cls=plotly.utils.PlotlyJSONEncoder), latest=projected.to_dict("records"))


@app.get("/api/v2/forecast")
def real_forecast():
    try:
        horizon = int(request.args.get("hours","24"))
        if not 1 <= horizon <= 24:
            raise ValueError
    except (TypeError,ValueError):
        return jsonify(error="hours must be an integer between 1 and 24"),400
    series, regressor, report = real_model()
    frame = forecast_v2.forecast(series,regressor,report,horizon)
    return jsonify(station=report["station"], model=report["selected"], origin=str(series.index[-1]),
                   timezone="America/New_York (local wall clock)", data_kind="historical station-level estimates",
                   forecast=[{"timestamp":str(ts), **{k:round(float(v),2) for k,v in row.items()}} for ts,row in frame.iterrows()])


@app.get("/api/v2/benchmark")
def real_benchmark():
    return jsonify(real_model()[2])


@app.get("/healthz")
def health():
    advanced_model()
    return jsonify(status="ready")


@lru_cache(maxsize=1)
def advanced_model():
    return transit_core.read_registry(), transit_core.load_snapshots()


def station_from_request():
    station = int(request.args.get("station","459"))
    if station not in transit_core.STATIONS:
        raise ValueError("Unknown station")
    return station


@app.get("/")
def advanced_dashboard():
    try:
        station = station_from_request()
    except (TypeError,ValueError):
        return render_template("error.html",message="Unknown station."),400
    registry, data = advanced_model()
    report=registry["report"]
    detail=report["stations"][str(station)]
    series=data[station,2025]
    projected=transit_core.predict_registry(registry,station,series)
    chart=go.Figure()
    recent=series.tail(168)
    chart.add_trace(go.Scatter(x=recent.index,y=recent,mode="lines",name="Observed estimate",line=dict(color="#38d9bb")))
    chart.add_trace(go.Scatter(x=projected.index,y=projected.lower,line=dict(width=0),showlegend=False))
    chart.add_trace(go.Scatter(x=projected.index,y=projected.upper,line=dict(width=0),fill="tonexty",fillcolor="rgba(93,190,255,.20)",name="90% nominal interval"))
    chart.add_trace(go.Scatter(x=projected.index,y=projected.forecast,name="Forecast",line=dict(color="#78baff",dash="dash")))
    chart.update_layout(template="plotly_dark",paper_bgcolor="#101d2e",plot_bgcolor="#101d2e",margin=dict(l=40,r=15,t=15,b=45),yaxis_title="Hourly rider entries",legend=dict(orientation="h"))
    return render_template("v3.html",details=detail,report=report,stations=transit_core.STATIONS,station=station,
                           chart=json.dumps(chart,cls=plotly.utils.PlotlyJSONEncoder))


@app.get("/api/v3/forecast")
def advanced_forecast():
    try:
        station=station_from_request()
        horizon=int(request.args.get("hours","24"))
        if not 1<=horizon<=24:
            raise ValueError
    except (TypeError,ValueError):
        return jsonify(error="station must be 459, 61 or 602; hours must be an integer 1–24"),400
    registry,data=advanced_model()
    detail=registry["report"]["stations"][str(station)]
    series=data[station,2025]
    frame=transit_core.predict_registry(registry,station,series,horizon)
    return jsonify(station_id=station,station=detail["station"],model=detail["selected"],
                  forecast_origin=str(series.index[-1]),timezone="America/New_York (local wall clock)",
                  forecast=[{"timestamp":str(ts),**{k:round(float(v),2) for k,v in row.items()}} for ts,row in frame.iterrows()])


@app.get("/api/v3/benchmark")
def advanced_benchmark():
    return jsonify(advanced_model()[0]["report"])


if __name__ == '__main__':
    app.run()
