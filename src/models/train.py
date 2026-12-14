import hashlib
import json
import os
import time
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import FunctionTransformer, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from src.config import config, location
from src.features import MODEL_COLUMNS, RAW_COLUMNS, add_features


def make_pipeline(estimator):
    numeric = Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())])
    return Pipeline([('features', FunctionTransformer(add_features, validate=False)),
                     ('preprocess', ColumnTransformer([('numeric', numeric, MODEL_COLUMNS)])),
                     ('model', estimator)])


def candidates(seed):
    return {
        'dummy': (DummyClassifier(strategy='prior'), {}),
        'logistic_regression': (LogisticRegression(max_iter=1000, class_weight='balanced', random_state=seed), {'model__C': [0.1, 1.0]}),
        'decision_tree': (DecisionTreeClassifier(class_weight='balanced', random_state=seed), {'model__max_depth': [4, 8]}),
        'random_forest': (RandomForestClassifier(n_estimators=80, class_weight='balanced_subsample', n_jobs=2, random_state=seed), {'model__max_depth': [8, 14]}),
        'xgboost': (XGBClassifier(n_estimators=120, eval_metric='logloss', tree_method='hist', n_jobs=2, random_state=seed, scale_pos_weight=100), {'model__max_depth': [3, 5], 'model__learning_rate': [0.05, 0.1]}),
    }


def metrics(y, probability, threshold):
    prediction = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {
        'pr_auc': float(average_precision_score(y, probability)),
        'roc_auc': float(roc_auc_score(y, probability)),
        'brier': float(brier_score_loss(y, probability)),
        'precision': float(precision_score(y, prediction, zero_division=0)),
        'recall': float(recall_score(y, prediction, zero_division=0)),
        'f1': float(f1_score(y, prediction, zero_division=0)),
        'false_positives_per_1000_legitimate': float(fp / (tn + fp) * 1000),
        'confusion_matrix': [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def best_threshold(y, probability):
    precision, recall, thresholds = precision_recall_curve(y, probability)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[int(np.argmax(f1))])


def main():
    os.environ['MLFLOW_RECORD_ENV_VARS_IN_MODEL_LOGGING'] = 'false'
    cfg = config()
    folder = location(cfg['processed_dir'])
    train = pd.read_parquet(folder / 'train.parquet')
    validation = pd.read_parquet(folder / 'validation.parquet')
    test = pd.read_parquet(folder / 'test.parquet')
    x_train, y_train = train[RAW_COLUMNS], train['Class'].astype(int)
    x_val, y_val = validation[RAW_COLUMNS], validation['Class'].astype(int)
    x_test, y_test = test[RAW_COLUMNS], test['Class'].astype(int)
    db = location(cfg['mlflow_db']).resolve()
    mlflow.set_tracking_uri(f'sqlite:///{db}')
    mlflow.set_registry_uri(f'sqlite:///{db}')
    mlflow.set_experiment('payment-fraud-benchmark')
    dataset_hash = hashlib.sha256(location(cfg['raw_csv']).read_bytes()).hexdigest()
    cv = TimeSeriesSplit(n_splits=3)
    results = {}
    best = None
    for name, (estimator, grid) in candidates(cfg['seed']).items():
        started = time.perf_counter()
        with mlflow.start_run(run_name=name) as run:
            search = GridSearchCV(make_pipeline(estimator), grid, scoring='average_precision', cv=cv, n_jobs=2, refit=True)
            search.fit(x_train, y_train)
            probability = search.predict_proba(x_val)[:, 1]
            row = {'model': name, 'run_id': run.info.run_id, 'cv_pr_auc': float(search.best_score_),
                   'validation_pr_auc': float(average_precision_score(y_val, probability)),
                   'params': search.best_params_, 'train_seconds': round(time.perf_counter() - started, 2)}
            results[name] = row
            mlflow.log_params({'model': name, 'seed': cfg['seed'], 'dataset_sha256': dataset_hash, **search.best_params_})
            mlflow.log_metrics({'cv_pr_auc': row['cv_pr_auc'], 'val_pr_auc': row['validation_pr_auc'],
                                'train_seconds': row['train_seconds']})
            print(f"{name}: CV AP={row['cv_pr_auc']:.4f}, val AP={row['validation_pr_auc']:.4f}", flush=True)
            if best is None or row['validation_pr_auc'] > best['validation_pr_auc']:
                best = {**row, 'pipeline': search.best_estimator_, 'val_probability': probability}
    threshold = best_threshold(y_val, best['val_probability'])
    test_probability = best['pipeline'].predict_proba(x_test)[:, 1]
    report = {'dataset_sha256': dataset_hash, 'seed': cfg['seed'], 'split': 'chronological 70/15/15',
              'selection_metric': 'validation average precision', 'threshold_metric': 'validation F1',
              'winner': best['model'], 'threshold': threshold,
              'validation': metrics(y_val, best['val_probability'], threshold),
              'test': metrics(y_test, test_probability, threshold), 'benchmark': results,
              'split_sizes': {'train': len(train), 'validation': len(validation), 'test': len(test)}}
    reports = location(cfg['reports_dir'])
    reports.mkdir(exist_ok=True)
    (reports / 'evaluation.json').write_text(json.dumps(report, indent=2))
    artifacts = location(cfg['artifacts_dir'])
    artifacts.mkdir(exist_ok=True)
    joblib.dump(best['pipeline'], artifacts / 'champion.joblib')
    manifest = {'model': best['model'], 'threshold': threshold, 'run_id': best['run_id'],
                'dataset_sha256': dataset_hash, 'registered_model': cfg['registered_model']}
    with mlflow.start_run(run_id=best['run_id']):
        mlflow.log_metrics({'selected_threshold': threshold, 'test_pr_auc': report['test']['pr_auc'],
                            'test_roc_auc': report['test']['roc_auc'], 'test_f1': report['test']['f1']})
        mlflow.log_artifact(str(reports / 'evaluation.json'))
        model_info = mlflow.sklearn.log_model(best['pipeline'], name='model', input_example=x_train.iloc[:2],
                                             registered_model_name=cfg['registered_model'])
    client = MlflowClient()
    versions = client.search_model_versions(f"name='{cfg['registered_model']}'")
    version = max(versions, key=lambda v: int(v.version))
    client.set_registered_model_alias(cfg['registered_model'], 'champion', version.version)
    client.set_model_version_tag(cfg['registered_model'], version.version, 'threshold', str(threshold))
    manifest.update({'model_version': str(version.version), 'model_uri': model_info.model_uri})
    (artifacts / 'champion.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps({'winner': best['model'], 'threshold': threshold, 'test': report['test'], 'model_version': version.version}))


if __name__ == '__main__':
    main()
