import pandas as pd
import pytest
import numpy as np
from src.config import config, location
from src.data.split import split_frame
from src.features import RAW_COLUMNS, add_features
from src.models.volume_regression import windows


def test_chronological_split_has_no_time_overlap():
    frame = pd.DataFrame({'Time': range(100), 'Amount': range(100), 'V1': range(100), 'Class': [i % 2 for i in range(100)]})
    parts = split_frame(frame)
    assert parts['train']['Time'].max() < parts['validation']['Time'].min()
    assert parts['validation']['Time'].max() < parts['test']['Time'].min()
    assert sum(len(part) for part in parts.values()) == len(frame)


def test_log_amount_and_no_time_feature():
    frame = pd.DataFrame([{**{name: 0.0 for name in RAW_COLUMNS}, 'Time': 1.0, 'Class': 1}])
    result = add_features(frame)
    assert result['log_amount'].iloc[0] == 0.0
    assert 'Time' not in result and 'Class' not in result


def test_split_rejects_single_class_part():
    frame = pd.DataFrame({'Time': range(100), 'Amount': range(100), 'V1': range(100), 'Class': [0] * 99 + [1]})
    with pytest.raises(ValueError):
        split_frame(frame)


def test_spark_feature_matches_online_transform():
    cfg = config()
    frame = pd.read_parquet(location(cfg['processed_dir']) / 'all.parquet').head(100)
    expected = add_features(frame)['log_amount'].to_numpy()
    np.testing.assert_allclose(expected, frame['log_amount'].to_numpy(), rtol=1e-12)


def test_regression_target_is_next_window():
    frame = pd.DataFrame({'Time': [0, 300, 301, 600, 601, 602, 900, 901, 902, 903], 'Amount': [1.0] * 10})
    features = windows(frame)
    assert len(features) == 1
    row = features.iloc[0]
    assert (row['count_lag2'], row['count_lag1'], row['count'], row['next_count']) == (1, 2, 3, 4)
