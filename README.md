# 🏦 Home Credit Default Risk — End-to-End MLOps Scoring Service

A production-grade Machine Learning & MLOps microservice designed to assess borrower creditworthiness and predict the probability of loan default. This repository covers the complete ML lifecycle: from exploratory data analysis (EDA), feature engineering, and 5-fold stacking ensemble training to profit-based threshold optimization, SHAP explainability, PSI drift monitoring, and containerized FastAPI deployment.

---

## 📌 Key Features

- **5-Fold Stacking Ensemble:** Combines cross-validated **LightGBM** and **XGBoost** models with a **Logistic Regression** meta-model blender, evaluated on banking metrics (**ROC-AUC**, **Gini**, **KS-Score**).
- **Profit-Based Cut-Off Optimization (`optimize_threshold.py`):** Dynamically calculates optimal PD thresholds by maximizing expected portfolio net profit (factoring in Net Interest Margin and Loss Given Default) and assigns actionable risk tiers (`A_Low_Risk`, `B_Medium_Risk`, `C_High_Risk`, `D_Reject`).
- **Feature Store Enrichment (`Production/feature_store.py`):** Automatically enriches raw client applications with historical bureau and previous loan aggregations by `SK_ID_CURR` to prevent data leakage at inference time.
- **SHAP Adverse Action Reason Codes:** Computes **Top-3 SHAP risk factors** per applicant using `TreeExplainer` and maps them to human-readable banking reason codes for regulatory transparency.
- **Real-Time & Batch Drift Monitoring (`Production/drift.py`):** Tracks **Population Stability Index (PSI)** for incoming features and predicted probabilities against the training baseline (`drift_baseline.json`).
- **FastAPI Microservice (v2.0.0):** High-performance REST API with strict **Pydantic v2** data contracts (`extra="forbid"`), supporting both **synchronous real-time scoring** and **asynchronous background batch scoring** (`202 Accepted` + task polling).
- **Docker & CI/CD Ready:** Containerized with Docker & Docker Compose, backed by automated unit/integration tests (`pytest`) and GitHub Actions CI.

---

## 🏗 Project Structure

```text
home-credit-scoring/
│
├── .github/                                 # GitHub Actions CI/CD workflows
├── FeatureStore/                            # Historical feature aggregations (.parquet)
├── Models/                                  # Serialized models & MLOps artifacts
│   ├── lgbm_folds.joblib                    # 5-fold LightGBM pipelines
│   ├── xgb_folds.joblib                     # 5-fold XGBoost pipelines
│   ├── meta_model.joblib                    # Stacking Logistic Regression meta-model
│   ├── threshold_config.json                # Profit-optimized risk grade thresholds
│   ├── drift_baseline.json                  # Training distribution baseline for PSI
│   └── metrics.json                         # OOF banking validation metrics
│
├── Notebooks/                               # Research & experimentation pipeline
│   ├── 01_data_preroration.ipynb            # EDA, feature engineering & aggregation
│   ├── 02_preparation_tuning.ipynb          # Optuna/GridSearch model optimization
│   └── 03_oof_blend_submission.ipynb        # Out-of-Fold training & stacking ensemble
│
├── Production/                              # Production inference & API layer
│   ├── app.py                               # FastAPI application, async tasks & endpoints
│   ├── schemas.py                           # Pydantic v2 request/response data contracts
│   ├── predict.py                           # CreditScoringService, risk grading & SHAP
│   ├── feature_store.py                     # Historical feature lookup & enrichment
│   ├── drift.py                             # Live & batch PSI DriftMonitor
│   └── pipeline.py                          # Custom scikit-learn transformers
│
├── tests/                                   # Unit & integration test suite
├── train_models.py                          # End-to-end 5-fold training & OOF export script
├── optimize_threshold.py                    # Financial Profit/Loss cut-off optimizer (CLI)
├── verify_fastapi.py                        # API verification script
├── Dockerfile                               # Container build instructions
├── docker-compose.yml                       # Container orchestration
├── requirements.txt                         # Production Python dependencies
└── README.md                                # Project documentation
```

---

## 🚀 Quick Start

### Option 1: Run with Docker Compose (Recommended)

Make sure you have [Docker](https://www.docker.com/) installed and running on your machine.

```bash
# Build and start the service in detached mode
docker-compose up --build -d
```

Or using Docker directly:
```bash
# 1. Build the Docker image
docker build -t credit-scoring-api:v2 .

# 2. Run the container in detached mode
docker run -d -p 8000:8000 --name credit_scoring credit-scoring-api:v2
```

Once the container is running:
- **API Base URL:** `http://localhost:8000`
- **Interactive Swagger UI Documentation:** `http://localhost:8000/docs`

---

### Option 2: Local Setup (Without Docker)

```bash
# 1. Create and activate a virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start the FastAPI server
uvicorn Production.app:app --host 0.0.0.0 --port 8000 --reload
```

---

## ⚙️ MLOps Workflows

- **Recalibrate Business Thresholds (No Retraining Required):**
  Update `Models/threshold_config.json` from saved OOF predictions (`Models/meta_oof_predictions.parquet`) when economic parameters (Net Interest Margin or LGD) change:
  ```bash
  python optimize_threshold.py --margin 0.18 --lgd 0.70
  ```

- **Full Ensemble Retraining:**
  When `DriftMonitor` detects significant data drift (`PSI >= 0.25`), retrain the 5-fold stacking ensemble and recalculate cut-off thresholds:
  ```bash
  python train_models.py
  python optimize_threshold.py
  ```

- **Run Automated Tests:**
  ```bash
  pytest tests/
  ```

---

## 📡 API Usage Examples

### 1. Health Check
**`GET /`**
```json
{
  "message": "Credit Scoring API is online and healthy.",
  "version": "2.0.0",
  "endpoints": {
    "predict_sync": "/predict",
    "predict_batch_async": "/predict/batch/async",
    "task_status": "/tasks/{task_id}",
    "drift_live_metrics": "/metrics/drift",
    "drift_batch_evaluate": "/metrics/drift/evaluate",
    "documentation": "/docs"
  }
}
```

### 2. Synchronous Single Client Prediction
**`POST /predict`**

> **Note:** Only `SK_ID_CURR` is strictly required; all other ~115 demographic, financial, and housing fields defined in `Production/schemas.py` are optional and automatically enriched via `FeatureStore`. See `/docs` for the full schema.

**Request Payload (Minimal Valid Example):**
```json
{
  "data": {
    "SK_ID_CURR": 100002,
    "AMT_INCOME_TOTAL": 202500.0,
    "AMT_CREDIT": 406597.5,
    "AMT_ANNUITY": 24700.5,
    "DAYS_BIRTH": -9461,
    "DAYS_EMPLOYED": -637
  }
}
```

**Response:**
```json
{
  "status": "success",
  "prediction": {
    "SK_ID_CURR": 100002,
    "probability": 0.2841,
    "risk_grade": "D_Reject",
    "lgbm_prob": 0.2795,
    "xgb_prob": 0.2889,
    "top_risk_factors": [
      "Low External Credit Score (Bureau 2)",
      "Short or Unstable Employment History",
      "High Annuity-to-Credit Payment Burden"
    ]
  }
}
```

### 3. Asynchronous Portfolio Batch Scoring
**`POST /predict/batch/async`** (Returns `202 Accepted`)

**Request Payload:**
```json
{
  "data": [
    {
      "SK_ID_CURR": 100002,
      "AMT_INCOME_TOTAL": 202500.0,
      "AMT_CREDIT": 406597.5
    },
    {
      "SK_ID_CURR": 100003,
      "AMT_INCOME_TOTAL": 270000.0,
      "AMT_CREDIT": 1293502.5
    }
  ]
}
```

**Response:**
```json
{
  "status": "queued",
  "task_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "total_records": 2,
  "created_at": "2026-12-05T18:00:00+00:00",
  "check_status_url": "/tasks/a1b2c3d4-e5f6-7890-abcd-ef1234567890"
}
```
Poll **`GET /tasks/{task_id}`** to retrieve job status (`queued`, `processing`, `completed`, `failed`) and final scoring results.

### 4. Drift Monitoring (PSI)
- **`GET /metrics/drift`** — Returns the real-time PSI drift report computed over the live inference buffer against the training baseline.
- **`POST /metrics/drift/evaluate`** — Computes an on-demand PSI drift assessment for an incoming batch of applications.

---

## 🛠 Tech Stack

- **Machine Learning & Explainability:** LightGBM, XGBoost, Scikit-Learn, Category Encoders, SHAP, SciPy, Pandas, NumPy, Joblib
- **API & Validation:** FastAPI, Uvicorn, Pydantic v2
- **MLOps, Testing & Deployment:** Docker, Docker Compose, Pytest, GitHub Actions CI
