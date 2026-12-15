import json
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pathlib import Path
from src.config import ROOT
from src.serving.predictor import Predictor
from src.serving.schemas import Prediction, Transaction

REQUESTS = Counter('fraud_http_requests_total', 'HTTP requests', ['method', 'path', 'status'])
LATENCY = Histogram('fraud_http_request_duration_seconds', 'HTTP request duration', ['path'])


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.predictor = Predictor()
    except Exception:
        app.state.predictor = None
    yield


app = FastAPI(title='Payment Fraud Risk', version='1.0', lifespan=lifespan)


@app.middleware('http')
async def observe(request: Request, call_next):
    start = time.perf_counter()
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    except Exception:
        status = 500
        raise
    finally:
        path = request.url.path
        REQUESTS.labels(request.method, path, str(status)).inc()
        LATENCY.labels(path).observe(time.perf_counter() - start)


def predictor(request: Request) -> Predictor:
    instance = request.app.state.predictor
    if instance is None:
        raise HTTPException(503, 'Model unavailable')
    return instance


def log_predictions(transactions: list[Transaction], predictions: list[Prediction], inference_ms: float):
    path = Path(os.getenv('PREDICTION_LOG_PATH', str(ROOT / 'logs' / 'predictions.jsonl')))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as handle:
        for item, result in zip(transactions, predictions):
            handle.write(json.dumps({'timestamp': datetime.now(timezone.utc).isoformat(),
                                     'features': item.model_dump(),
                                     'probability': result.fraud_probability,
                                     'prediction': result.prediction,
                                     'inference_ms': inference_ms,
                                     'model_version': result.model_version}) + '\n')


@app.get('/health')
def health():
    return {'status': 'ok'}


@app.get('/ready')
def ready(request: Request):
    model = predictor(request)
    return {'status': 'ready', 'model_version': model.version}


@app.post('/predict', response_model=Prediction)
def predict_one(transaction: Transaction, request: Request):
    start = time.perf_counter()
    result = predictor(request).predict([transaction])[0]
    log_predictions([transaction], [result], (time.perf_counter() - start) * 1000)
    return result


@app.post('/predict/batch', response_model=list[Prediction])
def predict_batch(transactions: list[Transaction], request: Request):
    if not transactions or len(transactions) > 100:
        raise HTTPException(422, 'Batch size must be 1 to 100')
    start = time.perf_counter()
    result = predictor(request).predict(transactions)
    log_predictions(transactions, result, (time.perf_counter() - start) * 1000)
    return result


@app.get('/metrics')
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
