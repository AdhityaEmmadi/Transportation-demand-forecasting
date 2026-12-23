import numpy as np
import pandas as pd
import pytest
import forecast_v2 as v2
import app

def test_data_raw_and_missing():
    series=v2.load_data()
    assert len(series)==5136
    assert series.notna().sum()==5092
    assert series.isna().sum()==44
    assert series.index.freq == pd.offsets.Hour()

def test_features_do_not_use_future():
    s=v2.load_data()
    o=1000
    first,*_=v2.features(s,[o])
    changed=s.copy();changed.iloc[o+1:]=1000000
    latter,*_=v2.features(changed,[o])
    pd.testing.assert_frame_equal(first,latter)
    assert (first.horizon==np.arange(1,25)).all()
    assert first.iloc[-1].daily==s.iloc[o]

def test_partition_respects_target_end():
    s=v2.load_data()
    x,y,o=v2.rows(s,3000,3500,6)
    t=o+x.horizon.to_numpy()
    assert min(t)>=3000 and max(t)<3500
    assert np.isfinite(y).all()
    assert np.array_equal(y,s.to_numpy()[t])

def test_real_dashboard_and_api():
    with app.app.test_client() as c:
        page=c.get("/single-station")
        assert page.status_code==200
        assert b"40 St-Lowery St" in page.data
        assert b"Original synthetic demo" in page.data
        benchmark=c.get("/api/v2/benchmark").json
        assert benchmark["selected"]==min(benchmark["validation"],key=lambda k:benchmark["validation"][k]["mae"])
        assert 0<=benchmark["interval"]["holdout_coverage"]<=1
        assert "legacy_recursive_raw" in benchmark["test"]
        for h in (1,6,24):
            response=c.get(f"/api/v2/forecast?hours={h}")
            assert response.status_code==200
            f=response.json["forecast"]
            assert len(f)==h
            assert all(0<=i["lower"]<=i["forecast"]<=i["upper"] for i in f)
        for h in (0,25,"bad",1.5):
            assert c.get(f"/api/v2/forecast?hours={h}").status_code==400
        assert c.get("/healthz").status_code==200
