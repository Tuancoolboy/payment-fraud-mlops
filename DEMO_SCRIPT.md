# Two-minute portfolio walkthrough

1. **Problem and data (20s):** Explain that this is fraud risk ranking on the public ULB/Worldline benchmark, with 492 fraud labels among 284,807 transactions. State that PCA fields prevent direct use on MoMo transactions.
2. **Data pipeline (25s):** Show `reports/data_quality.json` and `reports/splits.json`. Mention Spark schema checks, Parquet output, chronological split, and train-only preprocessing.
3. **Models (35s):** Open `RUN_RESULTS.md` or MLflow. Compare Dummy, Logistic Regression, Decision Tree, Random Forest, and XGBoost. Show why PR-AUC and false positives matter for rare fraud. Point to validation-selected threshold and untouched test results.
4. **Serving (25s):** Open Streamlit, select a known fraud example, predict, then show FastAPI `/docs` and the Registry `champion` version. Inputs are anonymized benchmark fields.
5. **Monitoring and breadth (25s):** Show Prometheus/Grafana request metrics, observed versus simulated Evidently drift, and SHAP plots. Mention the separate volume regression and transaction clustering reports to cover the ML algorithm breadth in `file.md`.

Close with the limitation: there are no live MoMo events or delayed production outcomes, so the demo proves the engineering workflow and benchmark result only.
