"""Publish a few fixed, anonymized held-out examples for the static demo."""
import json
import pandas as pd
from src.config import config, location
from src.features import PCA_COLUMNS


def main():
    cfg = config()
    test = pd.read_parquet(location(cfg['processed_dir']) / 'test.parquet')
    examples = []
    for label in (0, 1):
        for number, (_, row) in enumerate(test[test['Class'] == label].head(3).iterrows(), start=1):
            examples.append({
                'id': f'example-{len(examples) + 1}',
                'title': f'Example {len(examples) + 1:02d}',
                'known_label': label,
                'features': {name: float(row[name]) for name in ['Time', 'Amount'] + PCA_COLUMNS},
            })
    destination = location('web/examples.json')
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps({'source': 'held-out ULB/Worldline test split', 'examples': examples}, indent=2) + '\n')
    print(f'Exported {len(examples)} examples to {destination}')


if __name__ == '__main__':
    main()
