"""Exercise the running Compose stack and write a small verification artifact."""
import json
import time
from datetime import datetime, timezone
import joblib
import pandas as pd
import requests
from streamlit.testing.v1 import AppTest
from src.config import config, location
from src.features import PCA_COLUMNS, RAW_COLUMNS


def main():
    cfg = config()
    row = pd.read_parquet(location(cfg['processed_dir']) / 'test.parquet').iloc[0]
    payload = {name: float(row[name]) for name in ['Time', 'Amount'] + PCA_COLUMNS}
    session = requests.Session()
    api = 'http://127.0.0.1:8000'
    for _ in range(30):
        try:
            if session.get(f'{api}/ready', timeout=5).status_code == 200:
                break
        except requests.RequestException:
            pass
        time.sleep(1)
    else:
        raise RuntimeError('API did not become ready within 30 seconds')
    checks = {}
    checks['health'] = session.get(f'{api}/health', timeout=15).json()['status'] == 'ok'
    ready = session.get(f'{api}/ready', timeout=15)
    checks['ready'] = ready.status_code == 200 and ready.json()['status'] == 'ready'
    result = session.post(f'{api}/predict', json=payload, timeout=15)
    checks['predict'] = result.status_code == 200 and 0 <= result.json()['fraud_probability'] <= 1
    batch = session.post(f'{api}/predict/batch', json=[payload, payload], timeout=15)
    checks['batch'] = batch.status_code == 200 and len(batch.json()) == 2
    checks['reject_invalid'] = session.post(f'{api}/predict', json={**payload, 'Amount': -1}, timeout=15).status_code == 422
    checks['metrics'] = 'fraud_http_requests_total' in session.get(f'{api}/metrics', timeout=15).text
    checks['streamlit'] = session.get('http://127.0.0.1:8501/_stcore/health', timeout=15).status_code == 200
    streamlit_app = AppTest.from_file(str(location('app/streamlit_app.py'))).run(timeout=30)
    checks['streamlit_render'] = not streamlit_app.exception and streamlit_app.title[0].value == 'Payment fraud risk demo'
    streamlit_app.button[0].click().run(timeout=30)
    checks['streamlit_predict'] = not streamlit_app.exception and bool(streamlit_app.metric) and streamlit_app.metric[0].label == 'Estimated fraud probability'
    checks['mlflow'] = session.get('http://127.0.0.1:5001/', timeout=15).status_code == 200
    checks['prometheus'] = session.get('http://127.0.0.1:9090/-/ready', timeout=15).status_code == 200
    targets = session.get('http://127.0.0.1:9090/api/v1/targets', timeout=15).json()['data']['activeTargets']
    checks['prometheus_scrape'] = any(t['labels'].get('job') == 'fraud-api' and t['health'] == 'up' for t in targets)
    checks['grafana'] = session.get('http://127.0.0.1:3000/api/health', timeout=15).status_code == 200
    local = joblib.load(location(cfg['artifacts_dir']) / 'champion.joblib')
    expected = float(local.predict_proba(pd.DataFrame([payload])[RAW_COLUMNS])[0, 1])
    parity_error = abs(expected - result.json()['fraud_probability'])
    checks['artifact_parity'] = parity_error < 1e-10
    report = {'timestamp_utc': datetime.now(timezone.utc).isoformat(),
              'model_version': ready.json().get('model_version'),
              'probability_parity_abs_error': parity_error, 'checks': checks}
    destination = location('evidence/stack_verification.json')
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(report, indent=2))
    print(json.dumps(report))
    if not all(checks.values()):
        raise SystemExit('Stack verification failed')


if __name__ == '__main__':
    main()
