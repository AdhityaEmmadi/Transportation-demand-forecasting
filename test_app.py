import numpy as np
import pandas as pd
import pytest

import app
import model


@pytest.fixture(scope='module')
def client(tmp_path_factory):
    patch = pytest.MonkeyPatch()
    cache = tmp_path_factory.mktemp('transit-tests') / 'test.pkl'
    patch.setattr(model, 'MODEL_PATH', cache)
    patch.setattr(app, 'df', None)
    patch.setattr(app, 'metrics', None)
    patch.setattr(app, 'model_wrapper', None)
    app.app.config['TESTING'] = True
    with app.app.test_client() as test_client:
        yield test_client
    patch.undo()


def test_cold_and_warm_dashboard_show_residuals(client):
    cold = client.get('/legacy')
    assert cold.status_code == 200
    assert b'One-step residuals' in cold.data
    assert b'Forecast (6h)' in cold.data
    app.df = None
    app.metrics = None
    app.model_wrapper = None
    warm = client.get('/legacy')
    assert warm.status_code == 200
    assert b'One-step residuals' in warm.data


@pytest.mark.parametrize('hours', [1, 24])
def test_supported_horizon(client, hours):
    client.get('/legacy')
    target = app.df.index[-1] + pd.Timedelta(hours=hours)
    response = client.post('/predict', json={'datetime': target.isoformat()})
    assert response.status_code == 200
    assert response.json['predicted_value'] >= 0
    assert response.json['target_datetime'] == target.strftime('%Y-%m-%d %H:%M:%S')


@pytest.mark.parametrize('minutes', [0, 30, 90, 1441, 1500])
def test_invalid_horizon(client, minutes):
    client.get('/legacy')
    target = app.df.index[-1] + pd.Timedelta(minutes=minutes)
    assert client.post('/predict', json={'datetime': target.isoformat()}).status_code == 400


@pytest.mark.parametrize('payload', [{'datetime': 'not a date'}, {}, ['bad'], {'datetime': 'NaT'}])
def test_invalid_json_payload(client, payload):
    assert client.post('/predict', json=payload).status_code == 400


def test_recursive_features_match_training_formula():
    class Recorder:
        def __init__(self):
            self.rows = []

        def predict(self, row):
            self.rows.append(row.iloc[0])
            return [4.0]

    recorder = Recorder()
    history = list(np.linspace(1, 3, 24))
    predictions = model.forecast_from(recorder, pd.Timestamp('2026-01-01 09:00'), history, 2)
    assert len(predictions) == 2
    assert len(history) == 24
    assert recorder.rows[0]['rolling_std_3'] == pytest.approx(np.std(history[-3:], ddof=1))
    assert recorder.rows[1]['lag_1'] == 4.0


def test_dataset_preserves_hourly_spacing():
    data = model.load_and_preprocess_data()
    assert (data.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all()
    assert (data.index.minute == 0).all()
