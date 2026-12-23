"""Offline drift and data-quality check. Thresholds are illustrative, not alerts."""
import json
import numpy as np
from transit_core import load_snapshots, read_registry, STATIONS

def check():
    data=load_snapshots()
    report=read_registry()["report"]
    result={}
    for station in STATIONS:
        reference=data[station,2024].tail(28*24)
        recent=data[station,2025].tail(28*24)
        change=(recent.mean()-reference.mean())/reference.mean()
        missing=float(recent.isna().mean())
        coverage=report["stations"][str(station)]["interval"]["holdout_coverage"]
        flags=[]
        if abs(change)>.20:flags.append("mean changed by >20%")
        if missing>.02:flags.append("missing observations >2%")
        if coverage<.85:flags.append("historical holdout interval coverage below 85%")
        result[str(station)]={"recent_mean":float(recent.mean()),"reference_mean":float(reference.mean()),
                              "relative_mean_change_pct":float(100*change),"missing_fraction":missing,
                              "historical_test_interval_coverage":coverage,"flags":flags}
    return result

if __name__=="__main__":print(json.dumps(check(),indent=2))
