"""Direct multi-horizon transit forecasting with chronological model selection.

The target is the raw recorded count. Missing hours remain missing. All
features use only the origin or earlier data; calendar features are known.
"""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from xgboost import XGBRegressor
from fetch_mta import DATA

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "benchmark-v2.json"
HORIZON = 24
WEEKS = (168, 336, 504, 672)

def load_data(path=DATA):
    frame = pd.read_csv(path)
    index = pd.to_datetime(frame.transit_timestamp, errors="raise")
    values = pd.to_numeric(frame.passenger_count, errors="raise")
    if index.isna().any() or index.duplicated().any() or (index != index.dt.floor("h")).any():
        raise ValueError("Invalid or duplicate hourly timestamps")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid ridership counts")
    series = pd.Series(values.to_numpy(dtype=float), index=pd.DatetimeIndex(index), name="passengers").sort_index()
    return series.asfreq("h")

def features(series, origins, horizon=HORIZON):
    """Construct features with the target timestamp, but only pre-origin counts."""
    if not isinstance(horizon, int) or not 1 <= horizon <= HORIZON:
        raise ValueError("Horizon must be 1–24")
    origins = np.asarray(origins, dtype=int)
    if np.any(origins < max(WEEKS)) or np.any(origins >= len(series)):
        raise ValueError("Origins require four weeks of history")
    o = np.repeat(origins, horizon)
    h = np.tile(np.arange(1, horizon + 1), len(origins))
    t = o + h
    dates = series.index[0] + pd.to_timedelta(t, unit="h")
    y = series.to_numpy()
    x = pd.DataFrame({
        "horizon": h, "hour": dates.hour, "weekday": dates.dayofweek,
        "hour_sin": np.sin(2*np.pi*dates.hour/24), "hour_cos": np.cos(2*np.pi*dates.hour/24),
        "weekend": dates.dayofweek >= 5,
        "holiday": dates.normalize().isin(USFederalHolidayCalendar().holidays(dates.min().normalize(), dates.max().normalize())),
        "last": y[o], "last_1": y[o-1], "last_2": y[o-2],
        "origin_avg_6": series.rolling(6, min_periods=1).mean().to_numpy()[o],
        "origin_avg_24": series.rolling(24, min_periods=1).mean().to_numpy()[o],
        "daily": y[t-24],
    })
    for lag in WEEKS:
        x[f"week_{lag//168}"] = y[t-lag]
    weeks = x[[f"week_{i}" for i in range(1, 5)]]
    x["weekly_median"] = weeks.median(axis=1)
    x["weekly_mean"] = weeks.mean(axis=1)
    x["weekly_std"] = weeks.std(axis=1)
    return x, o, t, dates

def predictions(model, x):
    med = x.weekly_median.fillna(x.daily).fillna(x.origin_avg_24).fillna(0).to_numpy()
    daily = x.daily.fillna(x.weekly_median).fillna(x.origin_avg_24).fillna(0).to_numpy()
    weekly = x.week_1.fillna(x.weekly_median).fillna(x.origin_avg_24).fillna(0).to_numpy()
    direct = np.maximum(0, model.predict(x))
    return {"daily_naive": daily, "weekly_naive": weekly, "four_week_median": med,
            "direct_xgboost": direct, "50_50_blend": (direct+med)/2}

def metrics(y, p):
    err = np.abs(y-p)
    return {"mae": float(err.mean()), "rmse": float(np.sqrt(np.mean((y-p)**2))),
            "wape_pct": float(100*err.sum()/y.sum()) if y.sum() else None, "n": int(len(y))}

def rows(series, start, stop, stride):
    # Entire target window is inside designated partition; no future input.
    first = max(start-1, max(WEEKS))
    first += (stride-1-first) % stride  # consistent wall-clock origin schedule
    origins = np.arange(first, stop-HORIZON, stride)
    x, o, t, _ = features(series, origins)
    y = series.to_numpy()[t]
    # Only score observed targets; do not impute ground truth.
    valid = np.isfinite(y)
    return x.loc[valid].reset_index(drop=True), y[valid], o[valid]

def legacy_reference(series, train_stop, x, origins, train_series=None):
    """Original recursive feature set adapted to the same raw count target.

    Missing historical inputs are passed as NaN to XGBoost; target rows
    without observations are excluded. No smoothing, so comparisons are fair.
    """
    import preprocessing as pp
    from model import make_model
    raw = (series if train_series is None else train_series).to_frame("passenger_count")
    raw["passenger_count_log"] = np.log1p(raw.passenger_count)
    raw = pp.create_advanced_features(raw)
    tr = raw.iloc[:train_stop].dropna(subset=["passenger_count_log"])
    features_list = pp.get_feature_names()
    reg = make_model()
    reg.fit(tr[features_list], tr.passenger_count_log)
    unique = np.unique(origins)
    hist = np.array([np.log1p(series.iloc[o-24+1:o+1].to_numpy()) for o in unique])
    all_preds = []
    for h in range(1, HORIZON+1):
        date = series.index[unique] + pd.Timedelta(hours=h)
        recent = hist[:, -3:]
        f = pd.DataFrame({
            "hour":date.hour,"dayofweek":date.dayofweek,"month":date.month,
            "day":date.day,"weekofyear":date.isocalendar().week.to_numpy(dtype=int),
            "is_weekend":date.dayofweek>=5,"morning_peak":date.hour.isin([7,8,9]),
            "evening_peak":date.hour.isin([17,18,19]),"lag_1":hist[:,-1],
            "lag_2":hist[:,-2],"lag_24":hist[:,-24],
            "rolling_mean_3":recent.mean(axis=1),"rolling_std_3":recent.std(axis=1,ddof=1),
        })
        pred = reg.predict(f[features_list])
        all_preds.append(np.maximum(0,np.expm1(pred)))
        hist = np.column_stack([hist,pred])
    return np.array(all_preds).T[np.searchsorted(unique,origins),x.horizon.to_numpy(dtype=int)-1]

def train_and_evaluate(series):
    n = len(series)
    a,b,c = (int(n*f) for f in (.60,.75,.85))
    train, yt, _ = rows(series, 0, a, 3)
    val, yv, _ = rows(series, a,b,6)
    cal, yc, _ = rows(series,b,c,6)
    test, ys, test_origins = rows(series,c,n,6)
    m = XGBRegressor(n_estimators=240, max_depth=4, learning_rate=.045,
                     subsample=.85, colsample_bytree=.85, objective="reg:absoluteerror",
                     random_state=42, n_jobs=2)
    m.fit(train, yt)
    vpred = predictions(m,val)
    validation = {k:metrics(yv,p) for k,p in vpred.items()}
    selected = min(validation, key=lambda k:validation[k]["mae"])
    # Calibrate separately from selection and final holdout.
    errs = np.abs(yc-predictions(m,cal)[selected])
    widths = {}
    for h in range(1,HORIZON+1):
        e = np.sort(errs[cal.horizon.to_numpy()==h])
        rank = min(len(e), int(np.ceil((len(e)+1)*.90)))
        widths[h] = float(e[rank-1])
    ps = predictions(m,test)
    ps["legacy_recursive_raw"] = legacy_reference(series,a,test,test_origins)
    result = {}
    for k,p in ps.items():
        result[k] = {str(h):metrics(ys[test.horizon<=h],p[test.horizon<=h]) for h in (6,24)}
    w = test.horizon.map(widths).to_numpy()
    pred = ps[selected]
    coverage = float(np.mean((ys>=np.maximum(0,pred-w)) & (ys<=pred+w)))
    report = {"station":"40 St-Lowery St (7)", "station_id":459,
              "observed_hours":int(series.notna().sum()),"missing_hours":int(series.isna().sum()),
              "start":str(series.index[0]),"end":str(series.index[-1]),
              "partitions":{"train_end":str(series.index[a-1]),"validation_start":str(series.index[a]),
                            "calibration_start":str(series.index[b]),"test_start":str(series.index[c])},
              "validation":validation,"selected":selected,"test":result,
              "interval":{"nominal":.90,"holdout_coverage":coverage,"mean_full_width":float((pred+w-np.maximum(0,pred-w)).mean()),"half_width_by_horizon":widths}}
    return m, report

def forecast(series, model, report, horizon=HORIZON):
    x, _, _, dates = features(series, [len(series)-1], horizon)
    p = predictions(model,x)[report["selected"]]
    w = x.horizon.map({int(k):v for k,v in report["interval"]["half_width_by_horizon"].items()}).to_numpy()
    return pd.DataFrame({"forecast":p,"lower":np.maximum(0,p-w),"upper":p+w}, index=dates)

if __name__ == "__main__":
    series = load_data()
    model, report = train_and_evaluate(series)
    report["data_sha256"] = hashlib.sha256(DATA.read_bytes()).hexdigest()
    REPORT.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps({k:report[k] for k in ("selected","test","interval")},indent=2))
