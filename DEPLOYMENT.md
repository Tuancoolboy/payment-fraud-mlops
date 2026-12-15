# Live deployment

- UI: <https://payment-fraud-risk.vercel.app> (Vercel project `payment-fraud-risk`, root directory `web`)
- API: <https://payment-fraud-risk-api.onrender.com/docs> (Render service `payment-fraud-risk-api`, Singapore, free plan)
- Source: <https://github.com/Tuancoolboy/payment-fraud-mlops> (`main` is the deployment branch)

The browser sends `GET /api/ready` and `POST /api/predict` to the Vercel site. The rewrite in `web/vercel.json` forwards these requests to Render, so the browser uses one origin. `web/examples.json` contains six fixed, anonymized examples from the held-out test split. Their labels are displayed for context after scoring. The demo lets visitors change `Amount`; the other features remain fixed because the dataset's PCA transform is unavailable for new raw transactions.

## Model deployment

The Render service installs `requirements-deploy.txt` and starts:

```bash
uvicorn src.serving.main:app --host 0.0.0.0 --port $PORT
```

It sets `MODEL_SOURCE=local`, `MODEL_ARTIFACT_DIR=deployment/model`, and `PREDICTION_LOG_PATH=/tmp/predictions.jsonl`. The checked-in joblib file is a frozen export of the champion selected in local MLflow. The deployed API does not connect to the local MLflow registry. After retraining and evaluating a new model, run these from the repository root and review the changed artifact and examples before committing:

```bash
python -m scripts.export_deploy_model
python -m scripts.export_deploy_examples
```

`render.yaml` records the API service configuration. The Vercel project is connected to the same GitHub repo with `web` as its root directory and automatically deploys changes to `main`. The Render service was created with equivalent settings and its auto-deploy option is enabled. If a push does not trigger a Render build, deploy the current commit with `render deploys create srv-dcgdmj5bedkc73b2kovg --commit <commit-sha> --wait --confirm`.

## Verify

```bash
curl https://payment-fraud-risk-api.onrender.com/ready
curl https://payment-fraud-risk.vercel.app/api/ready
python -c "import json; print(json.dumps(json.load(open('web/examples.json'))['examples'][0]['features']))" | curl -H 'Content-Type: application/json' --data-binary @- https://payment-fraud-risk.vercel.app/api/predict
```

Expected: both readiness calls return HTTP 200 with a model version; prediction returns a probability, binary review flag, threshold, and model version. The free Render service can take time to wake after inactivity. Its `/tmp` prediction log is ephemeral; durable logs, alerts, and outcome-based monitoring require additional infrastructure. Local Docker Compose includes Prometheus and Grafana for service monitoring and MLflow for experiments.
