#!/bin/sh
set -eu
python -m scripts.download_data
python -m src.data.spark_processing
python -m src.data.split
python -m src.models.train
python -m src.models.volume_regression
python -m src.models.transaction_clusters
python -m src.models.explain
pytest -q
python -m scripts.export_evidence
