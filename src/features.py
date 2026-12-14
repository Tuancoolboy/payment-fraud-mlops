import numpy as np
import pandas as pd

PCA_COLUMNS = [f'V{i}' for i in range(1, 29)]
RAW_COLUMNS = ['Amount'] + PCA_COLUMNS
MODEL_COLUMNS = ['log_amount'] + PCA_COLUMNS


def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame[RAW_COLUMNS].copy()
    for name in RAW_COLUMNS:
        result[name] = pd.to_numeric(result[name], errors='coerce')
    result['log_amount'] = np.log1p(result['Amount'])
    return result[MODEL_COLUMNS]
