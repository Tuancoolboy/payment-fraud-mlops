import os
import pandas as pd
from fastapi.testclient import TestClient
from src.config import config, location
from src.features import PCA_COLUMNS
from src.serving.main import app
from src.serving.predictor import Predictor
from src.serving.schemas import Transaction


def test_prediction_and_rejection():
    os.environ['MODEL_SOURCE'] = 'local'
    cfg = config()
    row = pd.read_parquet(location(cfg['processed_dir']) / 'test.parquet').iloc[0]
    payload = {name: float(row[name]) for name in ['Time', 'Amount'] + PCA_COLUMNS}
    with TestClient(app) as client:
        assert client.get('/health').status_code == 200
        assert client.get('/ready').status_code == 200
        result = client.post('/predict', json=payload)
        assert result.status_code == 200, result.text
        assert 0 <= result.json()['fraud_probability'] <= 1
        assert client.post('/predict', json={**payload, 'Amount': -1}).status_code == 422
        assert client.post('/predict/batch', json=[]).status_code == 422
        assert 'fraud_http_requests_total' in client.get('/metrics').text


def test_registry_and_local_artifact_agree():
    cfg = config()
    row = pd.read_parquet(location(cfg['processed_dir']) / 'test.parquet').iloc[1]
    item = Transaction(**{name: float(row[name]) for name in ['Time', 'Amount'] + PCA_COLUMNS})
    os.environ['MODEL_SOURCE'] = 'local'
    local = Predictor().predict([item])[0].fraud_probability
    os.environ['MODEL_SOURCE'] = 'registry'
    registered = Predictor().predict([item])[0].fraud_probability
    assert abs(local - registered) < 1e-10
