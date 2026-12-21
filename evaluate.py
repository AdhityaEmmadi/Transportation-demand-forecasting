"""Compare recursive XGBoost to a daily seasonal naïve forecast."""
import numpy as np

import model
import preprocessing as pp
from utils import calculate_metrics


def evaluate(df, horizon, stride=24):
    x, y = pp.prepare_features(df)
    split = int(len(x) * 0.8)
    regressor = model.make_model()
    regressor.fit(x.iloc[:split], y.iloc[:split])
    actuals, forecasts, baseline = [], [], []
    for start in range(split, len(df) - horizon + 1, stride):
        history = y.iloc[start - 48:start].tolist()
        forecast = model.forecast_from(regressor, df.index[start - 1], history, horizon)
        forecast_target = df['passenger_count'].iloc[start:start + horizon]
        if not forecast.index.equals(forecast_target.index):
            raise ValueError('Expected a continuous hourly series.')
        actuals.extend(forecast_target)
        forecasts.extend(forecast)
        baseline.extend(np.expm1(history[-24:-24 + horizon] if horizon < 24 else history[-24:]))
    return len(actuals), calculate_metrics(actuals, forecasts), calculate_metrics(actuals, baseline)


if __name__ == '__main__':
    observations = model.load_and_preprocess_data()
    print('Horizon | Evaluated hours | XGB MAE | Daily-naïve MAE | XGB RMSE | Daily-naïve RMSE')
    for hours in (6, 24):
        count, xgb, naive = evaluate(observations, hours)
        print(f'{hours:>2}h | {count:>4} | {xgb["mae"]:.2f} | {naive["mae"]:.2f} | '
              f'{xgb["rmse"]:.2f} | {naive["rmse"]:.2f}')
