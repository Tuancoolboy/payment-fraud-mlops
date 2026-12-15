# Payment Fraud Risk — ML Engineering Portfolio

A new project that applies the ML engineering checklist and MoMo job requirements to **payment fraud detection**. The data is the public [ULB/Worldline credit-card benchmark](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), obtained from a [Hugging Face mirror](https://huggingface.co/datasets/David-Egea/Creditcard-fraud-detection). See [document.md](document.md) for the requirement mapping and dataset limits; the earlier churn design is archived in `docs/`.

**Live demo:** [Vercel UI](https://payment-fraud-risk.vercel.app) · [FastAPI docs](https://payment-fraud-risk-api.onrender.com/docs) · [Deployment guide](DEPLOYMENT.md). The static UI sends requests through a Vercel rewrite to the Render API. The API serves a frozen export of the locally selected champion model.

**Verified held-out result:** Random Forest PR-AUC **0.7670**, precision **0.8298**, recall **0.7500** on 42,724 later transactions. The split has 52 fraud cases in test; see [RUN_RESULTS.md](RUN_RESULTS.md) for the complete benchmark and limits.

For an interview or CV demo, use the short walkthrough in [DEMO_SCRIPT.md](DEMO_SCRIPT.md).

GitHub Actions runs lightweight unit checks on pushes and pull requests. The full Spark → MLflow → API test pipeline can be triggered manually through `workflow_dispatch`.

**CV bullet:** Built a reproducible payment-fraud benchmark on 284,807 transactions with PySpark, forward-time model comparison, MLflow Registry, FastAPI and drift/service monitoring; achieved 0.767 test PR-AUC and 0.187 false positives per 1,000 legitimate transactions.

## Pipeline

```text
OpenML CSV → PySpark validation + Parquet → chronological train/validation/test
           → 3-fold forward-time CV over 5 classifiers → validation model/threshold selection
           → held-out test → MLflow Registry → FastAPI + local Streamlit / Vercel demo
           → request metrics / drift reports / SHAP
```

The dataset has `Time`, `Amount`, anonymized `V1`–`V28`, and `Class` (fraud label). `Time` is used for a chronological 70/15/15 split but excluded from prediction. The sklearn pipeline computes `log1p(Amount)`, imputes/scales on training folds, and fits the estimator. No target or post-decision field enters the model. This dataset is extremely imbalanced, so PR-AUC is the selection metric; the validation set selects the decision threshold and the test set is evaluated once.

The project also covers the regression and clustering skills named in [`file.md`](file.md): a small next-window transaction volume regression benchmark, and unsupervised clustering of anonymized transaction patterns. Both are separate learning exercises on the same dataset. Their results are in `reports/volume_regression.json` and `reports/transaction_clusters.json`; neither is used as a fraud model feature.

## Reproduce locally

Requirements: Python 3.11, Java 17 or 21, and a CPU. The first command downloads the dataset from a public mirror without Kaggle credentials. Raw data and generated artifacts are ignored by Git.

The downloaded CSV is checked against SHA-256 `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89` before use.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
sh scripts/run_all.sh
```

The run writes `reports/data_quality.json`, `reports/splits.json`, `reports/evaluation.json`, SHAP images, `artifacts/champion.json`, and a local MLflow SQLite database. It copies small reports and plots into `evidence/` for CV review; raw transactions and model binaries remain ignored by Git. To inspect the experiment:

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --host 127.0.0.1 --port 5000
```

Start API and UI in separate terminals:

```bash
uvicorn src.serving.main:app --host 127.0.0.1 --port 8000
streamlit run app/streamlit_app.py
```

API docs: <http://127.0.0.1:8000/docs>. UI: <http://127.0.0.1:8501>. The API supports `/health`, `/ready`, `/predict`, `/predict/batch` (1–100 rows), and `/metrics`. It loads `payment-fraud-risk@champion` at startup. Set `MODEL_SOURCE=local` to use the exported joblib artifact instead. Invalid inputs receive HTTP 422 and an unavailable model receives 503.

To create observed and **simulated** drift reports, send a batch of 100 held-out examples to the API, then run Evidently:

```bash
python -m scripts.replay
python -m src.monitoring.drift --source replay
python -m src.monitoring.drift --source replay --simulate-shift
python -m scripts.export_evidence
```

The simulated report deliberately changes `Amount`; it is clearly labeled. The example inputs are replayed held-out rows, not live traffic. Input drift does not measure model accuracy. Actual performance monitoring requires later fraud outcomes.

## Docker Compose

```bash
docker compose --profile batch run --build --rm batch
docker compose up -d api ui mlflow prometheus grafana
```

Run batch and services in the same environment so local MLflow artifact paths match. Compose MLflow: <http://127.0.0.1:5001>. Prometheus: <http://127.0.0.1:9090>. Grafana: <http://127.0.0.1:3000>. The provisioned dashboard shows request rate, 5xx rate, and p95 latency.

After `docker compose up`, run `python -m scripts.verify_stack` to check the services, invalid-input handling, Prometheus scrape and API/model parity. It writes `evidence/stack_verification.json`.

Compose mounts the project at its host path as well as `/workspace` so MLflow artifact paths stay valid after a host or container training run. The API uses the Registry alias by default; set `MODEL_SOURCE=local` for the exported joblib fallback. Run Compose from the repository root so `${PWD}` resolves to that path.

## Portfolio limits

This is a benchmark on anonymized European card transactions, **not MoMo data**. Its PCA inputs are unavailable to a normal payment app without the original feature transform. The two-day window, unknown customer linkage, and scarce fraud labels limit generalization. SHAP describes model behavior for anonymized components and cannot explain the human cause of fraud. No claim of production readiness or retention impact is made.
