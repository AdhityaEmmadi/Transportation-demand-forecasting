"""Train and evaluate per-station direct models on 2024, confirm on fresh 2025.

All candidates and weights are fixed before the independent 2025 test.
No future ridership values are features. Native model artifacts, never pickle.
"""
from pathlib import Path
import hashlib
import json
import time
import warnings
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor, Booster
from forecast_v2 import features, metrics, predictions, legacy_reference, HORIZON, WEEKS
from fetch_snapshots import SNAPSHOT, STATIONS

ROOT=Path(__file__).resolve().parent
REGISTRY=ROOT/"registry-v3.json"
BENCHMARK=ROOT/"benchmark-v3.json"
CANDIDATES=("daily_naive","weekly_naive","four_week_median","trend_adjusted_median","direct_xgboost","direct_lightgbm","xgb_median_25","xgb_median_50","lgb_median_25","lgb_median_50","ensemble")
MODEL_PARAMS={
    "xgboost":{"n_estimators":240,"max_depth":4,"learning_rate":.045,"subsample":.85,"colsample_bytree":.85,"objective":"reg:absoluteerror","random_state":42,"n_jobs":2},
    "lightgbm":{"n_estimators":260,"num_leaves":24,"max_depth":5,"learning_rate":.04,"subsample":.85,"subsample_freq":1,"colsample_bytree":.85,"objective":"regression_l1","random_state":42,"n_jobs":2,"verbosity":-1,"deterministic":True,"force_col_wise":True},
}

def load_snapshots():
    raw=pd.read_csv(SNAPSHOT)
    if set(raw.station_id)!=set(STATIONS) or set(raw.year)!={2024,2025}:
        raise ValueError("Snapshot does not contain the expected stations and years")
    raw["ts"]=pd.to_datetime(raw.transit_timestamp,errors="raise")
    if raw.ts.isna().any() or (raw.ts!=raw.ts.dt.floor("h")).any() or raw.duplicated(["station_id","year","ts"]).any():
        raise ValueError("Invalid hourly grid")
    if not np.isfinite(raw.passenger_count).all() or (raw.passenger_count<0).any():
        raise ValueError("Counts must be finite and nonnegative")
    result={}
    for (station,year),g in raw.groupby(["station_id","year"]):
        index=pd.date_range(f"{year}-04-01",f"{year}-10-31 23:00",freq="h")
        y=g.set_index("ts").passenger_count.astype(float).sort_index()
        if not y.index.isin(index).all():
            raise ValueError("Timestamp outside declared partition")
        result[int(station),int(year)]=y.reindex(index)
    return result

def feature_frame(y,origins,horizon=24):
    x,o,t,dates=features(y,origins,horizon)
    # The extra features summarize only preceding observed windows.
    avg7=y.rolling(168,min_periods=120).mean().to_numpy()[o]
    avg28=y.rolling(672,min_periods=500).mean().to_numpy()[o]
    x["origin_week_mean"]=avg7
    x["origin_month_mean"]=avg28
    x["trend_ratio"]=np.clip(np.divide(avg7,avg28,out=np.ones_like(avg7),where=avg28>0),.65,1.35)
    x["trend_adjusted_median"]=x.weekly_median*x.trend_ratio
    x["hour_weekend"]=dates.hour+24*(dates.dayofweek>=5)
    # Encode booleans explicitly for consistent native-model inference.
    x=x.astype(float)
    return x,o,t,dates

def partition(y,start,stop,stride=6):
    first=max(start-1,max(WEEKS))
    first+=(stride-1-first)%stride
    origins=np.arange(first,stop-HORIZON,stride)
    if len(origins)==0: raise ValueError("Insufficient partition length")
    x,o,t,_=feature_frame(y,origins)
    actual=y.to_numpy()[t]
    observed=np.isfinite(actual)
    return x.loc[observed].reset_index(drop=True),actual[observed],o[observed]

def fit_models(x,y):
    return {"xgb":XGBRegressor(**MODEL_PARAMS["xgboost"]).fit(x,y),
            "lgb":LGBMRegressor(**MODEL_PARAMS["lightgbm"]).fit(x,y)}

def forecast_candidates(models,x):
    median=x.weekly_median.fillna(x.daily).fillna(x.origin_avg_24).fillna(0).to_numpy()
    daily=x.daily.fillna(x.weekly_median).fillna(x.origin_avg_24).fillna(0).to_numpy()
    weekly=x.week_1.fillna(x.weekly_median).fillna(x.origin_avg_24).fillna(0).to_numpy()
    trend=x.trend_adjusted_median.fillna(pd.Series(median,index=x.index)).to_numpy()
    p=np.maximum(0,models["xgb"].predict(x))
    q=np.maximum(0,models["lgb"].predict(x,num_threads=2))
    return dict(zip(CANDIDATES,(daily,weekly,median,trend,p,q,.25*p+.75*median,.5*p+.5*median,.25*q+.75*median,.5*q+.5*median,(p+q+median)/3)))

def select_model(dev):
    n=len(dev)
    # Expanding-window validation on two blocks, each separated from fitting.
    cuts=[int(n*f) for f in (.50,.65,.80)]
    losses={k:[] for k in CANDIDATES}
    fold_scores=[]
    for start,stop in zip(cuts,cuts[1:]):
        x,y,_=partition(dev,0,start,3)
        val,actual,_=partition(dev,start,stop,6)
        models=fit_models(x,y)
        p=forecast_candidates(models,val)
        for k in CANDIDATES: losses[k].extend(np.abs(actual-p[k]).tolist())
        fold_scores.append({"start":str(dev.index[start]),"end":str(dev.index[stop-1]),
                            "mae":{k:float(np.mean(np.abs(actual-p[k]))) for k in CANDIDATES}})
    score={k:float(np.mean(v)) for k,v in losses.items()}
    return min(score,key=score.get),score,fold_scores,cuts[-1]

def calibrate(actual,p,x):
    # Scale errors by demand level (floor protects low demand); width is fitted
    # on separate 2024 calibration observations, not on 2025 test.
    norm=np.maximum(25,np.sqrt(np.maximum(p,0))*5)
    err=np.abs(actual-p)/norm
    widths={}
    for h in range(1,25):
        e=np.sort(err[x.horizon.to_numpy()==h])
        k=min(len(e),int(np.ceil((len(e)+1)*.90)))
        widths[str(h)]=float(e[k-1])
    return widths

def bounds(p,x,widths):
    w=x.horizon.astype(int).astype(str).map(widths).to_numpy()*np.maximum(25,np.sqrt(np.maximum(p,0))*5)
    return np.maximum(0,p-w),p+w

def train_station(station,dev,test):
    selected,validation,folds,cut=select_model(dev)
    x,y,_=partition(dev,0,cut,3)
    models=fit_models(x,y)
    cal,cy,_=partition(dev,cut,len(dev),6)
    widths=calibrate(cy,forecast_candidates(models,cal)[selected],cal)
    # 2025 April is history-only warm-up. May-Oct is a genuinely separate year.
    tx,ty,origins=partition(test,30*24,len(test),6)
    forecasts=forecast_candidates(models,tx)
    forecasts["legacy_recursive_raw"]=legacy_reference(test,cut,tx,origins,train_series=dev)
    results={k:{str(h):metrics(ty[tx.horizon<=h],p[tx.horizon<=h]) for h in (6,24)} for k,p in forecasts.items()}
    pred=forecasts[selected];lo,hi=bounds(pred,tx,widths)
    prev=forecasts["legacy_recursive_raw"]
    report={"station_id":station,"station":STATIONS[station],"selected":selected,
            "observed_2024":int(dev.notna().sum()),"observed_2025":int(test.notna().sum()),
            "missing_2024":int(dev.isna().sum()),"missing_2025":int(test.isna().sum()),
            "validation_mae":validation,"folds":folds,"calibration_start":str(dev.index[cut]),
            "test_start":"2025-05-01","test_end":"2025-10-31 23:00",
            "test":results,"test_actual_total":float(ty.sum()),"test_abs_error":float(np.abs(ty-pred).sum()),
            "legacy_abs_error":float(np.abs(ty-prev).sum()),
            "interval":{"nominal":.9,"holdout_coverage":float(np.mean((ty>=lo)&(ty<=hi))),"mean_width":float((hi-lo).mean()),"width_by_horizon":widths},
            "data_quality":{"latest_observation":str(test.last_valid_index()),"missing_fraction":float(test.isna().mean())},
            "error_by_hour":{str(h):metrics(ty[tx.hour==h],pred[tx.hour==h]) for h in range(24) if np.any(tx.hour==h)},
            "error_by_horizon":{str(h):metrics(ty[tx.horizon==h],pred[tx.horizon==h]) for h in range(1,25)}}
    native={"xgb":models["xgb"].get_booster().save_raw(raw_format="json").decode(),"lgb":models["lgb"].booster_.model_to_string()}
    return report,native

def predict_registry(registry,station,series,horizon=24):
    key=str(station)
    stored=registry["models"][key]
    r=registry["report"]["stations"][key]
    xgb=XGBRegressor()
    xgb.load_model(bytearray(stored["xgb"],"utf-8"))
    lgb=Booster(model_str=stored["lgb"])
    x,_,_,dates=feature_frame(series,[len(series)-1],horizon)
    p=forecast_candidates({"xgb":xgb,"lgb":lgb},x)[r["selected"]]
    lo,hi=bounds(p,x,r["interval"]["width_by_horizon"])
    return pd.DataFrame({"forecast":p,"lower":lo,"upper":hi},index=dates)

def read_registry():
    reg=json.loads(REGISTRY.read_text())
    if hashlib.sha256(SNAPSHOT.read_bytes()).hexdigest()!=reg["report"]["snapshot_sha256"]:
        raise ValueError("Dataset changed; rerun python transit_core.py before serving")
    return reg

def main():
    t=time.monotonic()
    data=load_snapshots()
    reports={};models={}
    for station in STATIONS:
        r,m=train_station(station,data[station,2024],data[station,2025])
        reports[str(station)]=r;models[str(station)]=m
        print(station,r["selected"],r["test"][r["selected"]]["24"],"legacy",r["test"]["legacy_recursive_raw"]["24"],flush=True)
    count=sum(r["test"][r["selected"]]["24"]["n"] for r in reports.values())
    actual=sum(r["test_actual_total"] for r in reports.values())
    err=sum(r["test_abs_error"] for r in reports.values())
    legacy=sum(r["legacy_abs_error"] for r in reports.values())
    report={"snapshot_sha256":hashlib.sha256(SNAPSHOT.read_bytes()).hexdigest(),"stations":reports,
            "selection":"Two expanding 2024 validation folds; untouched 2025 May-Oct test; 2025 April warmup",
            "model_params":MODEL_PARAMS,
            "aggregate":{"test_pairs":count,"selected_mae":err/count,"legacy_mae":legacy/count,"relative_mae_reduction_pct":100*(legacy-err)/legacy,
                         "selected_wape_pct":100*err/actual,"legacy_wape_pct":100*legacy/actual,
                         "observed_hours":sum(r["observed_2024"]+r["observed_2025"] for r in reports.values())},
            "training_seconds":round(time.monotonic()-t,2)}
    BENCHMARK.write_text(json.dumps(report,indent=2)+"\n")
    REGISTRY.write_text(json.dumps({"report":report,"models":models},separators=(",",":"))+"\n")
    print(json.dumps(report["aggregate"],indent=2),flush=True)

if __name__=="__main__":
    main()
