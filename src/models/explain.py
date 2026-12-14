import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib
import pandas as pd
import shap
from src.config import config, location
from src.features import RAW_COLUMNS


def main():
    cfg = config()
    pipeline = joblib.load(location(cfg['artifacts_dir']) / 'champion.joblib')
    frame = pd.read_parquet(location(cfg['processed_dir']) / 'test.parquet')
    background_rows = frame.iloc[:20][RAW_COLUMNS]
    explanation_rows = pd.concat([frame[frame['Class'] == 1].head(1), frame[frame['Class'] == 0].head(9)])[RAW_COLUMNS]
    feature_step = pipeline.named_steps['features']
    preprocess = pipeline.named_steps['preprocess']
    background = preprocess.transform(feature_step.transform(background_rows))
    explained = preprocess.transform(feature_step.transform(explanation_rows))
    names = [name.removeprefix('numeric__') for name in pipeline.named_steps['preprocess'].get_feature_names_out()]
    estimator = pipeline.named_steps['model']
    explainer = shap.Explainer(estimator.predict_proba, background, algorithm='permutation', feature_names=names)
    values = explainer(explained, max_evals=2 * len(names) + 1)[:, :, 1]
    out = location(cfg['reports_dir'])
    out.mkdir(exist_ok=True)
    shap.plots.bar(values, show=False)
    plt.tight_layout()
    plt.savefig(out / 'shap_global.png', dpi=140)
    plt.close()
    shap.plots.beeswarm(values, show=False)
    plt.tight_layout()
    plt.savefig(out / 'shap_beeswarm.png', dpi=140)
    plt.close()
    shap.plots.waterfall(values[0], show=False)
    plt.tight_layout()
    plt.savefig(out / 'shap_local.png', dpi=140)
    plt.close()
    (out / 'shap_note.json').write_text(json.dumps({'model': json.loads((location(cfg['artifacts_dir']) / 'champion.json').read_text())['model'],
                                                    'background_rows': 20, 'explained_rows': 10, 'local_example_class': 1,
                                                    'note': 'SHAP explains model output for anonymized features; it does not identify causes of fraud.'}, indent=2))
    print('Saved SHAP plots')


if __name__ == '__main__':
    main()
