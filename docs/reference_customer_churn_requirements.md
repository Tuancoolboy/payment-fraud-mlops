# Customer Churn Prediction — Local ML Engineering Project

> **Mục tiêu:** Xây dựng một hệ thống Machine Learning end-to-end dự đoán khách hàng rời bỏ dịch vụ, ưu tiên kỹ năng phù hợp JD Machine Learning Engineer Trainee tại MoMo.
>
> **Phạm vi:** Local-first, CPU, không yêu cầu cloud hoặc GPU. Đây là tài liệu thiết kế và tiêu chí triển khai, không phải báo cáo kết quả thực nghiệm đã thực hiện.

## 1. Bài toán và dataset

- Input: thông tin sử dụng dịch vụ, hợp đồng, chi phí và đặc trưng khách hàng.
- Output: xác suất churn (0–1) và nhãn churn (0/1) theo ngưỡng đã chọn.
- Dataset đề xuất: [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), khoảng 7.000 khách hàng.
- Dataset nhỏ để phát triển nhanh; Spark local dùng để thực hành pipeline, không tuyên bố đã xử lý dữ liệu phân tán quy mô sản xuất.
- Dữ liệu là snapshot khách hàng, không phải lịch sử giao dịch MoMo. Không tạo feature về lịch sử giao dịch khi dataset không có dữ liệu đó.
- Mục tiêu nghiệp vụ minh họa: xác định nhóm khách hàng cần ưu tiên giữ chân; dự đoán churn không chứng minh chương trình giữ chân có hiệu quả.

## 2. Kiến trúc tổng thể

```mermaid
flowchart TD
    A[Raw CSV] --> B[PySpark: schema, cleaning, feature engineering]
    B --> C[Parquet: train / validation / test]
    C --> D[Scikit-learn / XGBoost benchmark]
    D --> E[Evaluate + SHAP]
    D --> F[MLflow Tracking]
    E --> G[MLflow Model Registry]
    F --> G
    G --> H[FastAPI: load champion model]
    I[Streamlit / API client] --> H
    H --> J[Churn probability + label]
    H --> K[Prediction logs]
    K --> L[Evidently: data drift]
    H --> M[Prometheus]
    M --> N[Grafana]
```

**Tách hai pipeline:**

- **Offline:** dataset → Spark → training → evaluation → MLflow Registry.
- **Online:** request → validation → preprocessing giống training → load model → prediction → logging và monitoring.

Spark không cần chạy mỗi khi người dùng gọi API. Xử lý batch và inference là hai trách nhiệm khác nhau.

## 3. Công nghệ và vai trò

| Công nghệ | Làm gì trong project | Ưu tiên |
|---|---|---|
| PySpark | Đọc CSV, kiểm tra schema, xử lý dữ liệu, tạo feature, ghi Parquet | P0 |
| Pandas / NumPy | EDA, chuẩn bị dữ liệu vừa bộ nhớ để train | P0 |
| Scikit-learn / XGBoost | Baseline, training, tuning, evaluation | P0 |
| MLflow | Lưu experiment, model artifact, version và alias champion | P0 |
| FastAPI / Pydantic | Serving, kiểm tra input và trả prediction | P0 |
| Docker Compose | Chạy các service local, dễ tái lập | P0 |
| SHAP | Giải thích dự đoán của model | P1 |
| Streamlit | Demo nhập thông tin khách hàng | P1 |
| Evidently | Data drift report | P1 |
| Prometheus / Grafana | Request rate, latency, error rate | P1 |
| DVC / Airflow / GitHub Actions | Dataset versioning và tự động hóa workflow | P2 |
| Kafka / Feast / Redis | Streaming và online feature retrieval, chỉ khi thực sự cần | P2 |

P0: bắt buộc cho MVP; P1: tăng chất lượng demo; P2: mở rộng sau. Không cần Kubernetes ở giai đoạn local.

## 4. Stage 1 — Data pipeline bằng PySpark

### 4.1 Schema và EDA

Các cột minh họa trong IBM Telco:

| Cột | Kiểu / vai trò |
|---|---|
| customerID | ID, không dùng trực tiếp làm feature |
| tenure | Số tháng sử dụng |
| MonthlyCharges | Chi phí hàng tháng |
| TotalCharges | Tổng chi phí |
| Contract | Loại hợp đồng |
| InternetService, PhoneService, ... | Thông tin dịch vụ |
| Churn | Target: Yes → 1, No → 0 |

Kiểm tra số dòng, missing values, trùng ID, kiểu dữ liệu, phân phối nhãn, churn rate theo Contract và tenure. Ép TotalCharges về số (chuỗi rỗng thành null), không tự ý gán missing thành 0 nếu không có căn cứ.

### 4.2 Spark code — ví dụ minh họa

```python
from pyspark.sql import SparkSession, functions as F

spark = SparkSession.builder.appName("customer-churn").master("local[2]").getOrCreate()
raw = spark.read.option("header", True).csv("data/raw/telco.csv")

clean = (raw
    .withColumn("tenure", F.col("tenure").cast("int"))
    .withColumn("MonthlyCharges", F.col("MonthlyCharges").cast("double"))
    .withColumn("TotalCharges", F.expr("try_cast(trim(TotalCharges) as double)"))
    .withColumn("target", F.when(F.col("Churn") == "Yes", 1)
                          .when(F.col("Churn") == "No", 0))
    .filter(F.col("customerID").isNotNull() & F.col("target").isNotNull())
    .drop("Churn")
)

# Feature engineering không cần fit tham số từ toàn bộ dataset.
features = clean.withColumn(
    "avg_charge_per_month",
    F.when(F.col("tenure") > 0, F.col("TotalCharges") / F.col("tenure"))
     .otherwise(F.lit(None).cast("double"))
)

features.groupBy("Contract").agg(
    F.count("*").alias("customers"),
    F.avg("target").alias("churn_rate")
).show()  # chỉ EDA; không dùng churn_rate này làm input model

features.write.mode("overwrite").parquet("data/processed/telco")
spark.stop()
```

Đây là snippet thiết kế, chưa được chạy. Trong code chính cần kiểm tra duplicate ID, schema, nhãn và lỗi cast. Chỉ sử dụng dữ liệu phân tích được phép trước thời điểm dự đoán.

### 4.3 Split và tránh leakage

- Snapshot: chia theo nhãn (stratified), seed 42; train/val/test 70/15/15, lưu danh sách ID và split cố định. Nếu nhiều record trên cùng khách hàng, split theo nhóm ID phù hợp để tránh trùng khách giữa các tập.
- Nếu sau này dùng dữ liệu theo thời gian: split theo mốc thời gian và tính feature chỉ từ lịch sử trước cutoff.
- Fit imputer, encoder, scaler, feature selector và các bước resampling **chỉ trên train hoặc từng training fold**. Validation/test chỉ transform.
- Không dùng customerID, target hoặc thông tin chỉ xuất hiện sau khi churn.
- Spark thực hiện biến đổi không cần học tham số; preprocessing học tham số nằm trong sklearn Pipeline để tái sử dụng khi serving.
- Xuất Parquet; với dataset nhỏ có thể đưa sang Pandas để train, không gọi toPandas cho dataset vượt RAM.

### 4.4 Spark cần học để phỏng vấn

- DataFrame; schema; select, filter, withColumn, groupBy, join.
- Partition, lazy evaluation, transformation/action và shuffle.
- Spark local khác Spark cluster: local sử dụng tài nguyên một máy.
- Window function: khi có lịch sử khách hàng nhiều dòng và timestamp.
- Nếu muốn benchmark quy mô: sinh dữ liệu tổng hợp 100K/1M dòng để so thời gian, RAM, throughput giữa Pandas và Spark; không dùng dữ liệu nhân bản để claim chất lượng ML.

## 5. Stage 2 — Training và benchmark

### 5.1 Danh sách model

| Model | Mục đích | Ưu tiên |
|---|---|---|
| Dummy classifier (majority/prior) | Baseline tối thiểu | P0 |
| Logistic Regression | Linear classification | P0 |
| Decision Tree | Cây quyết định | P0 |
| Random Forest | Bagging | P0 |
| XGBoost | Gradient boosting có regularization | P0 |
| Naive Bayes | Baseline xác suất; chọn biến thể phù hợp dữ liệu | P1 |
| KNN | Baseline dựa trên khoảng cách | P1 |
| AdaBoost | Boosting | P1 |
| Gradient Boosting | Boosting theo gradient | P1 |
| LightGBM / CatBoost | Thử nếu có thời gian | P2 |

Giữ phương pháp từ project Heart Disease. Không nhất thiết implement thuật toán from scratch. Logistic Regression là classification, không thay thế kiến thức Linear Regression dự báo giá trị liên tục.

### 5.2 Quy trình chuẩn

1. Đọc các tập Parquet và bỏ ID/target khỏi feature.
2. Tạo sklearn Pipeline: preprocessing → estimator.
3. Numerical: median imputation; scaling cho LR, KNN và các model nhạy với khoảng cách.
4. Categorical: most-frequent imputation, OneHotEncoder(handle_unknown="ignore"); chọn encoding phù hợp estimator.
5. Benchmark tất cả model trên cùng split. Dùng Stratified K-Fold trên train và GridSearchCV/RandomizedSearchCV theo PR-AUC (average precision) hoặc metric đã xác định.
6. Nếu cần class weight hoặc oversampling: chỉ thực hiện bên trong train fold.
7. Chọn hyperparameter và threshold từ CV/validation; không dùng test để điều chỉnh.
8. Đánh giá model cuối trên test một lần, lưu kết quả và baseline. Chỉ đưa model có tiêu chí chất lượng phù hợp vào registry.

Hyperparameter tối thiểu: LR (C), Decision Tree (max_depth), Random Forest (n_estimators, max_depth), XGBoost (learning_rate, max_depth, n_estimators, scale_pos_weight). Không cần grid quá lớn.

### 5.3 Metrics và threshold

| Metric | Ý nghĩa |
|---|---|
| Precision | Trong số khách được dự đoán churn, bao nhiêu thực sự churn |
| Recall | Trong số khách thực sự churn, model tìm được bao nhiêu |
| F1 | Cân bằng Precision và Recall |
| ROC-AUC | Khả năng xếp hạng hai lớp |
| PR-AUC (Average Precision) | Chất lượng xếp hạng lớp churn, hữu ích khi lệch nhãn |
| Confusion matrix | TP, TN, FP, FN tại threshold đã chọn |

Chọn threshold theo validation, ví dụ tối đa F1 hoặc đạt recall mục tiêu với precision tối thiểu phù hợp ngân sách retention. Không mặc định accuracy là tiêu chí tốt nhất. Nếu dùng xác suất để phân bổ ngân sách, đánh giá thêm calibration/Brier score.

### 5.4 SHAP

- Global importance và beeswarm để hiểu feature ảnh hưởng đến dự đoán.
- Local waterfall cho một khách hàng cụ thể.
- Với tree-based model, có thể sử dụng TreeSHAP; lấy đúng output class và tên feature sau preprocessing.
- SHAP giải thích hành vi model, không chứng minh nguyên nhân khách hàng rời bỏ.

## 6. Stage 3 — MLflow

- Mỗi run: model name, seed, dataset hash/version, feature schema, params, CV/validation metrics, thời gian train.
- Lưu estimator **cùng toàn bộ preprocessing pipeline**, threshold, schema, test report và SHAP artifact.
- Sau khi chọn model: register phiên bản, chỉ định alias champion.
- Model serving load artifact theo version hoặc alias; không train model mỗi request.
- Rollback bằng cách đổi alias về phiên bản đã kiểm thử và reload/redeploy có kiểm soát.

Ví dụ local tracking (chọn backend SQLite để giữ metadata và registry):

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --host 127.0.0.1 --port 5000
```

UI: http://localhost:5000. Nếu server chạy trong container, dùng hostname service và volume bền vững thay cho localhost; không mở public port.

## 7. Stage 4 — FastAPI + Streamlit

### API contract

| Endpoint | Nhiệm vụ |
|---|---|
| GET /health | Liveness |
| GET /ready | Kiểm tra model đã load |
| POST /predict | Dự đoán một khách |
| POST /predict/batch | Dự đoán nhiều khách với giới hạn kích thước |
| GET /metrics | Prometheus metrics |

Request: các raw feature cần thiết, không chứa target. Cần định nghĩa đầy đủ schema theo dataset, ví dụ tenure, MonthlyCharges, TotalCharges, Contract, InternetService...

Response minh họa (không phải kết quả model thật):

```json
{
  "churn_probability": 0.72,
  "prediction": 1,
  "threshold": 0.55,
  "model_version": "3"
}
```

- Load model một lần ở startup, xử lý batch bằng vectorized inference.
- Dùng chung feature transformation ở offline/online; không viết hai bộ logic khác nhau.
- Pydantic kiểm tra schema/range; trả 422 cho input không hợp lệ, 503 khi model chưa sẵn sàng.
- Không tự trả prediction=0 khi inference lỗi.
- Log timestamp, prediction, model version, latency và input feature cần thiết; tránh ghi identifier cá nhân không cần thiết.

Streamlit là giao diện demo: nhập dữ liệu → gọi FastAPI → hiển thị xác suất/nhãn/threshold và giải thích nếu đã triển khai. Không phải nơi training model.

## 8. Stage 5 — Monitoring

| Nhóm | Công cụ | Theo dõi |
|---|---|---|
| System health | Prometheus + Grafana | Request rate, p95 latency, error rate, CPU/RAM |
| Data quality | Validation/report | Missing, schema, range, unknown category |
| Data drift | Evidently | So sánh reference features với prediction inputs mới |
| Model performance | Offline evaluation khi nhãn thực có | Precision, recall, F1, PR-AUC, calibration |

Data drift không đồng nghĩa model giảm accuracy. Vì churn có nhãn trễ, chỉ tính performance thật khi đã thu thập được outcome của khách hàng theo cửa sổ đánh giá. MVP có thể replay test hoặc tạo drift giả lập (ghi rõ đây là mô phỏng).

Minh họa: tăng phân phối MonthlyCharges trong batch mô phỏng, tạo báo cáo drift; Grafana quan sát p95 latency khi gửi nhiều request. Không tự động retrain chỉ vì drift; cần kiểm tra chất lượng, dữ liệu và kết quả validation trước.

## 9. Cấu trúc repository đề xuất

```text
customer-churn-mlops/
├── document.md
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── docker-compose.yml
├── Dockerfile
├── configs/
│   └── train.yaml
├── data/
│   ├── raw/
│   └── processed/
├── src/
│   ├── data/
│   │   ├── spark_processing.py
│   │   ├── validate.py
│   │   └── split.py
│   ├── features/
│   │   └── transforms.py
│   ├── models/
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   └── register.py
│   ├── serving/
│   │   ├── main.py
│   │   ├── schemas.py
│   │   └── predictor.py
│   └── monitoring/
│       ├── drift.py
│       └── metrics.py
├── app/
│   └── streamlit_app.py
├── infra/
│   ├── prometheus.yml
│   └── grafana/
├── tests/
│   ├── test_features.py
│   ├── test_splits.py
│   └── test_api.py
└── artifacts/
```

Không đưa raw dataset, model artifact lớn, credentials hoặc prediction logs vào Git. Viết hướng dẫn tải dataset. Pin phiên bản thư viện tương thích sau khi kiểm tra local; tránh hard-code đường dẫn tuyệt đối và secret.

## 10. Local runbook dự kiến

Yêu cầu: Python, Java tương thích với phiên bản PySpark chọn, Git, Docker Compose nếu dùng container. CPU đủ cho dataset IBM Telco. Thiết lập môi trường ảo; nếu chạy không cần Docker vẫn có thể chạy Spark, MLflow, FastAPI và Streamlit trực tiếp.

Các lệnh dưới đây là interface **cần xây dựng**, chưa phải lệnh của repository đã hoàn thiện:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Tải CSV vào data/raw/telco.csv
python -m src.data.spark_processing
python -m src.data.split

# Terminal 2: Tracking server
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --host 127.0.0.1 --port 5000

# Terminal 1: train, evaluate, register
python -m src.models.train --config configs/train.yaml
python -m src.models.evaluate --config configs/train.yaml
python -m src.models.register --config configs/train.yaml

# Terminal 3: serving
uvicorn src.serving.main:app --host 127.0.0.1 --port 8000

# Terminal 4: UI
streamlit run app/streamlit_app.py

# Check
curl http://localhost:8000/health
pytest -q
```

Windows: activate venv theo shell tương ứng. Sau khi hoàn thiện Docker Compose, có thể chạy MLflow/API/UI/monitoring bằng docker compose up -d; mount artifact/DB/log volumes và dùng service DNS nội bộ. Spark batch/training có thể chạy host để nhẹ hơn, nhưng artifact URI phải được API truy cập đúng.

## 11. Roadmap ưu tiên (do thời gian apply gấp)

| Phase | Việc cần làm | Kết quả |
|---|---|---|
| 1 — MVP | EDA + PySpark + split | Parquet, schema, kiểm tra leakage |
| 2 — Modeling | 4 model chính + tuning + metrics | Benchmark, best model |
| 3 — MLOps | MLflow + model registry + FastAPI | Model versioned, API predict |
| 4 — Demo | Streamlit + Docker Compose + test | Demo local chạy lại được |
| 5 — Monitoring | Evidently, Prometheus, Grafana | Báo cáo drift, dashboard |
| 6 — Mở rộng | 4 model phụ, SHAP, CI/CD, lịch chạy | Hoàn thiện portfolio |

Ưu tiên hoàn thành phase 1–5 trên một pipeline nhỏ trước; có thể chuyển SHAP lên phase 2 nếu thời gian cho phép. Không ngồi thiết lập nhiều service trước khi pipeline train/serve chạy được.

## 12. Tiêu chí nghiệm thu

- [ ] Raw data đọc được bằng PySpark; log số mẫu, null, duplicate và schema.
- [ ] Split không giao nhau, preprocessing fit train-only; seed có thể tái lập.
- [ ] Dummy + LR + DT + RF + XGBoost benchmark trên cùng protocol.
- [ ] Lưu validation metrics, test report, threshold và model artifact.
- [ ] MLflow hiển thị các run; registry có phiên bản được chọn.
- [ ] API load model không cần retrain, predict được mẫu hợp lệ và reject mẫu sai.
- [ ] Online feature transformation cho cùng input khớp offline.
- [ ] Streamlit demo gọi API local.
- [ ] Drift report so sánh reference/current, phân biệt mô phỏng với dữ liệu thật.
- [ ] Monitoring request count, latency và error rate.
- [ ] README hướng dẫn setup và run; tests pass; không có secret trong repo.
- [ ] Có video demo 2–3 phút: Spark → MLflow → API → monitoring.

## 13. Mapping với JD MoMo

| JD | Bằng chứng trong project khi hoàn thành |
|---|---|
| ML algorithms | Benchmark classification, giải thích Bagging/Boosting |
| Python | Source code, typing, tests |
| Big data processing such as Spark | ETL PySpark, partition/shuffle, benchmark có ghi rõ local |
| Build/evaluate ML models | CV, PR-AUC, threshold, SHAP |
| Productionize data pipelines/model | Parquet, versioned model, API, Compose |
| Monitoring | Data drift và service metrics |
| Product ownership | Tiêu chí churn, trade-off precision/recall, demo có thể chạy lại |

JD còn yêu cầu kiến thức regression và clustering: project churn chỉ trực tiếp giải quyết classification. Ôn Linear Regression và K-Means riêng; không giả vờ rằng classification đã bao phủ cả hai. Các project LLM/RAG/agent hiện có bổ sung Deep Learning và AI Agents.

## 14. Tham khảo và mở rộng sau

- [Customer Churn MLOps reference](https://github.com/ThuanNaN/aio2025-mlops-project01): tham khảo kiến trúc Feast, MLflow, API, drift, CI/CD; không coi toàn bộ hạ tầng đã tích hợp hoàn chỉnh.
- [Kafka-Spark Streaming reference](https://github.com/TinhAnhGitHub/kafka-spark-streaming): tham khảo readStream và JSON schema; hiện chỉ minh họa streaming cơ bản, không cần cho churn snapshot.
- Heart Disease Diagnosis: dùng lại phương pháp benchmark, feature engineering, selection và TreeSHAP, không sao chép kết quả metrics của dataset khác.
- Nếu cần Kafka/Redis sau: đổi sang dữ liệu có timestamp và lịch sử tương tác; Kafka chuyển event, Spark tính feature theo thời gian, Redis lưu feature mới nhất, Feast quản lý feature; API đọc theo customer_id. Cần xử lý late events/checkpoint và nhất quán offline/online.
- Online demo sau khi local ổn định: deploy Streamlit dùng model artifact; không cần public toàn bộ Spark, Kafka, MLflow. Với demo Streamlit gọi API public, cần môi trường backend riêng; demo trực tiếp load model là một biến thể đơn giản khác.

**Kết luận:** Điểm mạnh cần thể hiện là xây dựng ML lifecycle hoàn chỉnh và vận hành được hệ thống local, không phải số lượng framework hay thuật toán.
