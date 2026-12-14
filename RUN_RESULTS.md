# Verified local run — 14 Dec 2026

## Dataset and split

The downloaded ULB/Worldline CSV has SHA-256 `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`. Spark read **284,807** transactions, including **492** labeled frauds; it found **1,081** exact duplicate rows and no missing/invalid fields. Duplicate rows are retained, with equal `Time` values kept in the same train/validation/test partition. No card or customer identifier is available for group validation.

| Partition | Transactions | Frauds | `Time` range |
|---|---:|---:|---:|
| Train | 199,364 | 384 | 0–132,928 |
| Validation | 42,719 | 56 | 132,929–151,327 |
| Test | 42,724 | 52 | 151,328–172,792 |

## Fraud classification

Three forward-time CV folds on train, a common validation set for model selection, and one held-out test evaluation. Average precision (PR-AUC) is the ranking metric. The threshold was selected by validation F1.

| Model | Train CV PR-AUC | Validation PR-AUC |
|---|---:|---:|
| Dummy prior | 0.0016 | 0.0013 |
| Logistic Regression | 0.7099 | 0.8185 |
| Decision Tree | 0.5163 | 0.3543 |
| **Random Forest** | **0.7645** | **0.8507** |
| XGBoost | 0.7798 | 0.8178 |

Random Forest won by validation PR-AUC. The selected threshold is **0.48694**. On test: **PR-AUC 0.7670**, ROC-AUC 0.9692, precision 0.8298, recall 0.7500, F1 0.7879. Confusion matrix: TN 42,664, FP 8, FN 13, TP 39. This is 0.187 false positives per 1,000 legitimate test transactions. The test has only 52 fraud cases, so these values have substantial sampling uncertainty.

MLflow registered model `payment-fraud-risk` version **2** after the complete Docker batch and set alias `champion`. Version 1 came from the equivalent host run. SHAP global, beeswarm and local plots were generated; their anonymized feature labels do not support causal interpretation.

## Other ML exercises from `file.md`

- **Regression:** Predict the next five-minute transaction count from completed windows. Ridge won validation MAE (31.00); held-out test MAE **38.28**, RMSE 50.80, R² 0.7934. The source covers about two days, so the result is an algorithm exercise, not a deployable capacity forecast.
- **Clustering:** MiniBatchKMeans fit five clusters without using fraud labels. Sample silhouette **0.0283**, indicating weak geometric separation. Fraud prevalence by cluster was calculated later on validation data only as a descriptive check. No cluster is treated as a fraud verdict.

## Service verification

The registry-backed FastAPI service returned `/ready` with version `2` and accepted a 100-row vectorized `/predict/batch` request. API and exported artifact probabilities matched exactly in the service check. All **14 stack checks** passed, including actual Streamlit script rendering and button prediction, invalid input rejection, `/metrics`, MLflow, Prometheus scrape and Grafana health; see [`evidence/stack_verification.json`](evidence/stack_verification.json). Evidently generated observed-input and explicitly simulated drift reports using **replayed held-out rows**, not live traffic. It flagged 28 of 29 columns in both reports; the small, repeatedly replayed current sample and later time period make this a functional demonstration, not evidence of live drift. Unit and integration tests: **8 passed on host and 8 passed in Docker**. See [`evidence/evaluation.json`](evidence/evaluation.json) and the other `evidence/` files for machine-readable metrics and plots.

No actual future fraud labels were available for online performance monitoring. The API replay is a functional check using held-out dataset rows, not live production traffic.
