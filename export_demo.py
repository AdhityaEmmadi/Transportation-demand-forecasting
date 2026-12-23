"""Export a portable static demo using native model-generated predictions."""
from pathlib import Path
import json
from transit_core import load_snapshots, read_registry, predict_registry, STATIONS

def main():
    data=load_snapshots();registry=read_registry()
    report=registry["report"]; output={}
    for station in STATIONS:
        series=data[station,2025]
        frame=predict_registry(registry,station,series)
        r=report["stations"][str(station)]
        output[str(station)]={
            "name":r["station"],"model":r["selected"],"metric":r["test"][r["selected"]]["24"],
            "legacy":r["test"]["legacy_recursive_raw"]["24"],"coverage":r["interval"]["holdout_coverage"],
            "history":[{"t":str(t),"y":None if v!=v else round(float(v),2)} for t,v in series.tail(72).items()],
            "forecast":[{"t":str(t),**{k:round(float(v),2) for k,v in row.items()}} for t,row in frame.iterrows()],
            "comparison":{k:{"mae":v["24"]["mae"],"wape":v["24"]["wape_pct"]} for k,v in r["test"].items()}}
    payload=json.dumps({"stations":output,"aggregate":report["aggregate"]},separators=(",",":")).replace("<","\\u003c")
    template=Path(__file__).with_name("demo-template.html").read_text()
    Path(__file__).with_name("index.html").write_text(template.replace("/*__DATA__*/",payload))
if __name__=="__main__":main()
