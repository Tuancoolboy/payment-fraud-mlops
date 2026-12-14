"""Secondary unsupervised exercise: cluster anonymized transaction patterns."""
import json
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from src.config import config, location
from src.features import RAW_COLUMNS, add_features


def main():
    cfg = config()
    folder = location(cfg['processed_dir'])
    train = pd.read_parquet(folder / 'train.parquet')
    validation = pd.read_parquet(folder / 'validation.parquet')
    sample = train.sample(n=min(20000, len(train)), random_state=cfg['seed'])
    scaler = StandardScaler().fit(add_features(sample[RAW_COLUMNS]))
    scaled = scaler.transform(add_features(sample[RAW_COLUMNS]))
    model = MiniBatchKMeans(n_clusters=5, batch_size=1024, n_init=3, random_state=cfg['seed'])
    model.fit(scaled)
    validation_clusters = model.predict(scaler.transform(add_features(validation[RAW_COLUMNS])))
    descriptive = validation[['Class', 'Amount']].copy()
    descriptive['cluster'] = validation_clusters
    clusters = descriptive.groupby('cluster').agg(transactions=('Class', 'size'), frauds=('Class', 'sum'),
                                                   fraud_rate=('Class', 'mean'), mean_amount=('Amount', 'mean'))
    report = {'task': 'unsupervised transaction pattern grouping', 'fit_rows': len(sample),
              'n_clusters': 5, 'silhouette_sample': float(silhouette_score(scaled[:1000], model.predict(scaled[:1000]))),
              'validation_clusters': [{**{'cluster': int(index)}, **{key: float(value) for key, value in row.items()}}
                                      for index, row in clusters.to_dict(orient='index').items()],
              'limit': 'Class was never used in clustering. Fraud rates are post-hoc descriptions on a rare-label dataset, not cluster accuracy.'}
    reports = location(cfg['reports_dir'])
    reports.mkdir(exist_ok=True)
    (reports / 'transaction_clusters.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({'task': 'transaction_clusters', 'n_clusters': 5, 'silhouette_sample': report['silhouette_sample']}))


if __name__ == '__main__':
    main()
