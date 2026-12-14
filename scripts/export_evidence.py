"""Keep small, reviewable results in Git without publishing raw transactions or model binaries."""
import json
import shutil
from src.config import location


def main():
    source = location('reports')
    destination = location('evidence')
    destination.mkdir(exist_ok=True)
    names = [
        'data_quality.json', 'splits.json', 'evaluation.json',
        'volume_regression.json', 'transaction_clusters.json',
        'shap_note.json', 'shap_global.png', 'shap_beeswarm.png', 'shap_local.png',
    ]
    for name in names:
        shutil.copy2(source / name, destination / name)
    drift = {}
    for label in ['observed', 'simulated']:
        path = source / f'drift_{label}.json'
        if path.exists():
            report = json.loads(path.read_text())
            result = report['evidently']['metrics'][0]['result']
            amount = report['evidently']['metrics'][1]['result']['drift_by_columns']['Amount']
            drift[label] = {'input_source': report.get('input_source', 'unknown'),
                            'reference_rows': report['reference_rows'], 'current_rows': report['current_rows'],
                            'drifted_columns': result['number_of_drifted_columns'],
                            'total_columns': result['number_of_columns'],
                            'amount_drift_score': amount['drift_score'],
                            'amount_test': amount['stattest_name']}
    if drift:
        (destination / 'drift_summary.json').write_text(json.dumps(drift, indent=2))
    print(f'Exported {len(names)} review artifacts to {destination}')


if __name__ == '__main__':
    main()
