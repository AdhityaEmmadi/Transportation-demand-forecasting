import numpy as np
import pandas as pd
import pytest
import transit_core as core
import app

def test_snapshot_and_registry():
    data=core.load_snapshots()
    assert len(data)==6 and all(len(s)==5136 for s in data.values())
    registry=core.read_registry()
    for station in core.STATIONS:
        report=registry["report"]["stations"][str(station)]
        assert report["selected"]==min(report["validation_mae"],key=report["validation_mae"].get)
        assert report["test_start"]=="2025-05-01"
        assert report["test"][report["selected"]]["24"]["n"]>10000

def test_features_independent_of_future():
    y=core.load_snapshots()[459,2024]
    x,*_=core.feature_frame(y,[1000])
    y2=y.copy();y2.iloc[1001:]=999999
    changed,*_=core.feature_frame(y2,[1000])
    pd.testing.assert_frame_equal(x,changed)

def test_each_station_api_and_intervals():
    with app.app.test_client() as c:
        for station in core.STATIONS:
            response=c.get(f"/api/v3/forecast?station={station}&hours=24")
            assert response.status_code==200
            f=response.json["forecast"]
            assert len(f)==24
            assert all(0<=v["lower"]<=v["forecast"]<=v["upper"] for v in f)
            page=c.get(f"/?station={station}")
            assert page.status_code==200
            assert b"Independent 2025 holdout" in page.data
        for url in ("/api/v3/forecast?station=123","/api/v3/forecast?hours=0","/api/v3/forecast?hours=25","/api/v3/forecast?hours=1.5"):
            assert c.get(url).status_code==400
        assert c.get("/api/v3/benchmark").status_code==200
        assert c.get("/healthz").json["status"]=="ready"
