import argparse
import json
import pandas as pd
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report
from src.config import config, location
from src.features import RAW_COLUMNS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--simulate-shift', action='store_true')
    parser.add_argument('--source', choices=['replay', 'live', 'unknown'], default='unknown')
    args = parser.parse_args()
    cfg = config()
    reference = pd.read_parquet(location(cfg['processed_dir']) / 'train.parquet')[RAW_COLUMNS].sample(n=5000, random_state=cfg['seed'])
    log_path = location('logs/predictions.jsonl')
    if not log_path.exists():
        raise FileNotFoundError('No prediction log; send API requests first')
    current = pd.DataFrame([json.loads(line)['features'] for line in log_path.read_text().splitlines() if line.strip()])[RAW_COLUMNS]
    if len(current) < 30:
        raise ValueError('Need at least 30 prediction rows for drift comparison')
    if args.simulate_shift:
        current = current.copy()
        current['Amount'] = current['Amount'] * 2 + 50
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference, current_data=current)
    reports = location(cfg['reports_dir'])
    reports.mkdir(exist_ok=True)
    label = 'simulated' if args.simulate_shift else 'observed'
    report.save_html(str(reports / f'drift_{label}.html'))
    payload = {'type': label, 'input_source': args.source, 'reference_rows': len(reference), 'current_rows': len(current),
               'note': 'Simulated Amount ×2 +50' if args.simulate_shift else 'Observed API inputs; no outcome labels',
               'evidently': report.as_dict()}
    (reports / f'drift_{label}.json').write_text(json.dumps(payload, indent=2, default=str))
    print(json.dumps({'type': label, 'reference_rows': len(reference), 'current_rows': len(current)}))


if __name__ == '__main__':
    main()
