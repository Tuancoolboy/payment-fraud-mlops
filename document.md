# Payment Fraud Risk — project specification

This project applies the engineering checklist in the [original churn design](docs/reference_customer_churn_requirements.md) and the ML Engineer role in [`file.md`](file.md) to a **different problem**: ranking card transactions for fraud review. The data is the public [ULB/Worldline credit-card benchmark](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), downloaded from a [Hugging Face mirror](https://huggingface.co/datasets/David-Egea/Creditcard-fraud-detection) that retains `Time`. It is not MoMo data, and its PCA features cannot be derived from an ordinary payment request.

## Product question and ML contract

The illustrative product question is: **which transactions should a review team inspect first?** The classifier returns a fraud probability and a validation-selected binary flag. False positives consume review capacity, while false negatives miss fraudulent events; both are reported. A flagged transaction is a queue candidate, not an automatic rejection.

The API accepts the anonymized `V1`–`V28` fields, `Amount`, and `Time`. `Time` is accepted for schema parity with the source data but is used only to split history; it is excluded from model features. `Class` is the label and never accepted as input. Online inference uses the exact same saved sklearn transformation and estimator as offline evaluation.

```mermaid
flowchart LR
  A[Public CSV] --> B[PySpark quality checks]
  B --> C[Parquet + time split]
  C --> D[Forward-time CV + model benchmark]
  D --> E[Validation selection + held-out test]
  E --> F[MLflow Registry champion]
  F --> G[FastAPI + Streamlit]
  G --> H[Prometheus + Grafana]
  G --> I[Prediction logs + Evidently]
```

| Requirement from original design and `file.md` | Fraud project implementation |
|---|---|
| Spark ingestion, quality checks, Parquet | Explicit numeric schema; null/invalid/duplicate and class counts; Parquet output |
| Leakage control | Chronological split by `Time`; `Time` and `Class` excluded from model input; imputation/scaling inside CV pipeline |
| Model comparison | Dummy, Logistic Regression, Decision Tree, Random Forest, XGBoost with forward-time 3-fold CV |
| Regression and clustering from `file.md` | Next-window transaction count regression (Dummy, Ridge, RF); unsupervised MiniBatchKMeans transaction grouping |
| Rare-class evaluation | PR-AUC for selection, ROC-AUC, precision, recall, F1, false positives per 1,000 legitimate transactions, Brier score |
| Threshold | Selected by validation F1; test evaluated once afterward |
| MLflow | SQLite experiment, full sklearn pipeline, registry version and `champion` alias |
| Serving/demo | FastAPI single and batch predictions; Streamlit example selector |
| Explainability/monitoring | SHAP plots; Evidently drift; Prometheus/Grafana request metrics |

The source is only two days of anonymized historical transactions. There is no customer ID to group across splits, no raw merchant/device features, and no way to validate this model on MoMo's distribution. A score is a research benchmark, not a production decision or evidence that a review action prevents fraud.

## Acceptance and evidence

- [x] PySpark reads the complete CSV, validates numeric schema, counts nulls, duplicates and labels, and writes Parquet.
- [x] Train/validation/test have nonoverlapping time ranges; learned preprocessing stays inside each training fold.
- [x] Dummy, Logistic Regression, Decision Tree, Random Forest and XGBoost use a shared forward-time CV protocol.
- [x] Model and threshold are selected on validation; the test set is evaluated once with rare-class metrics and a confusion matrix.
- [x] MLflow stores experiment runs and the full pipeline with a `champion` alias.
- [x] FastAPI loads the model once, validates input, predicts single/batch requests and exposes metrics.
- [x] Streamlit, Evidently, Prometheus and Grafana run in the local Compose stack.
- [x] SHAP, regression and clustering exercises have reviewable reports.
- [x] Host and Docker batch tests pass; [stack verification](evidence/stack_verification.json) checks all five services.

Read [RUN_RESULTS.md](RUN_RESULTS.md) for measured outcomes and [DEMO_SCRIPT.md](DEMO_SCRIPT.md) for a short walkthrough. The manual video recording suggested by the original design is outside the code artifact.
