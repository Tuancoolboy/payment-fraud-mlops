import json
import os
from pathlib import Path
import joblib
import pandas as pd
from src.config import config, location
from src.features import RAW_COLUMNS
from src.serving.schemas import Prediction, Transaction


class Predictor:
    def __init__(self):
        cfg = config()
        artifact_dir = Path(os.getenv('MODEL_ARTIFACT_DIR', cfg['artifacts_dir']))
        if not artifact_dir.is_absolute():
            artifact_dir = location(str(artifact_dir))
        manifest = json.loads((artifact_dir / 'champion.json').read_text())
        self.threshold = float(manifest['threshold'])
        self.version = str(manifest.get('model_version', 'local'))
        if os.getenv('MODEL_SOURCE', 'registry') == 'local':
            self.model = joblib.load(artifact_dir / 'champion.joblib')
            self.version = f'local-{self.version}'
        else:
            import mlflow
            import mlflow.sklearn
            from mlflow.tracking import MlflowClient
            db = location(cfg['mlflow_db']).resolve()
            mlflow.set_tracking_uri(f'sqlite:///{db}')
            mlflow.set_registry_uri(f'sqlite:///{db}')
            selected = MlflowClient().get_model_version_by_alias(cfg['registered_model'], 'champion')
            self.version = str(selected.version)
            self.threshold = float(selected.tags['threshold'])
            self.model = mlflow.sklearn.load_model(f"models:/{cfg['registered_model']}@champion")

    def predict(self, transactions: list[Transaction]) -> list[Prediction]:
        frame = pd.DataFrame([item.model_dump() for item in transactions])[RAW_COLUMNS]
        probabilities = self.model.predict_proba(frame)[:, 1]
        return [Prediction(fraud_probability=float(p), prediction=int(p >= self.threshold),
                           threshold=self.threshold, model_version=self.version) for p in probabilities]
