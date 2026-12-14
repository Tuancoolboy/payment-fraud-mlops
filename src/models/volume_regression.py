"""Secondary regression exercise: forecast the next 5-minute transaction count."""
import json
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from src.config import config, location


def windows(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame[['Time', 'Amount']].copy()
    data['window'] = (data['Time'] // 300).astype(int)
    grouped = data.groupby('window').agg(count=('Amount', 'size'), amount_sum=('Amount', 'sum'))
    grouped = grouped.reindex(range(int(data['window'].max()) + 1), fill_value=0)
    grouped['count_lag1'] = grouped['count'].shift(1)
    grouped['count_lag2'] = grouped['count'].shift(2)
    grouped['amount_lag1'] = grouped['amount_sum'].shift(1)
    grouped['next_count'] = grouped['count'].shift(-1)
    grouped['hour_sin'] = np.sin(2 * np.pi * (grouped.index * 300 % 86400) / 86400)
    grouped['hour_cos'] = np.cos(2 * np.pi * (grouped.index * 300 % 86400) / 86400)
    return grouped.iloc[2:-1].copy()


def scores(y, predicted):
    return {'mae': float(mean_absolute_error(y, predicted)),
            'rmse': float(np.sqrt(mean_squared_error(y, predicted))),
            'r2': float(r2_score(y, predicted))}


def main():
    cfg = config()
    data = pd.read_parquet(location(cfg['processed_dir']) / 'all.parquet', columns=['Time', 'Amount'])
    frame = windows(data)
    columns = ['count', 'count_lag1', 'count_lag2', 'amount_sum', 'amount_lag1', 'hour_sin', 'hour_cos']
    first, second = int(len(frame) * 0.7), int(len(frame) * 0.85)
    train, validation, test = frame.iloc[:first], frame.iloc[first:second], frame.iloc[second:]
    models = {
        'previous_window': None,
        'mean_baseline': DummyRegressor(),
        'ridge': make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), Ridge(alpha=10.0)),
        'random_forest': RandomForestRegressor(n_estimators=100, max_depth=6, n_jobs=2, random_state=cfg['seed']),
    }
    rows = {}
    fitted = {}
    for name, model in models.items():
        if model is None:
            prediction = validation['count'].to_numpy()
        else:
            model.fit(train[columns], train['next_count'])
            fitted[name] = model
            prediction = model.predict(validation[columns])
        rows[name] = {'validation': scores(validation['next_count'], prediction)}
    winner = min(rows, key=lambda name: rows[name]['validation']['mae'])
    test_prediction = test['count'].to_numpy() if winner == 'previous_window' else fitted[winner].predict(test[columns])
    report = {'task': 'predict next 5-minute transaction count using completed windows',
              'split': {'train_windows': len(train), 'validation_windows': len(validation), 'test_windows': len(test)},
              'winner': winner, 'selection_metric': 'validation MAE', 'models': rows,
              'test': scores(test['next_count'], test_prediction),
              'limit': 'Only about two days of data; this is a regression learning exercise, not a capacity forecast for MoMo.'}
    folder = location(cfg['reports_dir'])
    folder.mkdir(exist_ok=True)
    (folder / 'volume_regression.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({'task': 'volume_regression', 'winner': winner, 'test': report['test']}))


if __name__ == '__main__':
    main()
