import json
import requests
import pandas as pd
from src.config import config, location
from src.features import PCA_COLUMNS


def main():
    cfg = config()
    test = pd.read_parquet(location(cfg['processed_dir']) / 'test.parquet')
    sample = test.sample(n=100, random_state=cfg['seed'])
    payload = [{name: float(row[name]) for name in ['Time', 'Amount'] + PCA_COLUMNS} for _, row in sample.iterrows()]
    response = requests.post('http://127.0.0.1:8000/predict/batch', json=payload, timeout=30)
    response.raise_for_status()
    print(json.dumps({'sent': len(payload), 'received': len(response.json()), 'status': response.status_code}))


if __name__ == '__main__':
    main()
