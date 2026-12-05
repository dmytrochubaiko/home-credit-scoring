import os
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List

import pandas as pd
from fastapi import BackgroundTasks, FastAPI, HTTPException, status

from Production.drift import DriftMonitor
from Production.feature_store import FeatureStore
from Production.predict import CreditScoringService
from Production.schemas import (
    BatchTaskResponse,
    ClientApplication,
    ClientRequest,
    PredictionResponse,
    TaskStatusResponse,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "Models")
STORE_PATH = os.path.join(BASE_DIR, "FeatureStore", "feature_store_test.parquet")
BASELINE_PATH = os.path.join(MODEL_PATH, "drift_baseline.json")


def _execute_async_batch_scoring(task_id: str, app_dicts: List[Dict[str, Any]], app_state: Any):
    """
    Background worker function for asynchronous portfolio batch scoring.
    """
    try:
        app_state.tasks[task_id]["status"] = "processing"

        input_df = pd.DataFrame(app_dicts)
        enriched_df = app_state.feature_store.get_features(input_df)
        result_df = app_state.scoring_service.predict(enriched_df)

        # Record to live drift monitor
        if hasattr(app_state, "drift_monitor"):
            probs = result_df["probability"].to_numpy()
            app_state.drift_monitor.record_inference(enriched_df, probs)

        result_records = result_df.to_dict(orient="records")

        app_state.tasks[task_id]["status"] = "completed"
        app_state.tasks[task_id]["processed_records"] = len(result_records)
        app_state.tasks[task_id]["completed_at"] = datetime.now(timezone.utc).isoformat()
        app_state.tasks[task_id]["results"] = result_records
    except Exception as e:
        app_state.tasks[task_id]["status"] = "failed"
        app_state.tasks[task_id]["error"] = str(e)
        app_state.tasks[task_id]["completed_at"] = datetime.now(timezone.utc).isoformat()


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.scoring_service = CreditScoringService(MODEL_PATH)
        app.state.feature_store = FeatureStore(STORE_PATH)
        app.state.drift_monitor = DriftMonitor(BASELINE_PATH)
        app.state.tasks = {}
        print("Models, Feature Store, and Drift Monitor successfully loaded!")
    except Exception as e:
        print(f"Critical error during startup: {e}")
        raise

    yield

    print("Shutting down Credit Scoring API...")


app = FastAPI(
    title="Home Credit Risk Scoring & Decisioning API",
    description=(
        "Production-grade Fintech ML Microservice for Credit Default Risk assessment. "
        "Featuring 5-fold Stacking Ensemble (LightGBM + XGBoost + Logistic Regression), "
        "Pydantic v2 schemas, SHAP Reason Codes, PSI Drift Monitoring, and Async Portfolio Batch Scoring."
    ),
    version="2.0.0",
    lifespan=lifespan,
)


@app.get("/")
def home():
    return {
        "message": "Credit Scoring API is online and healthy.",
        "version": "2.0.0",
        "endpoints": {
            "predict_sync": "/predict",
            "predict_batch_async": "/predict/batch/async",
            "task_status": "/tasks/{task_id}",
            "drift_live_metrics": "/metrics/drift",
            "drift_batch_evaluate": "/metrics/drift/evaluate",
            "documentation": "/docs",
        },
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_credit(request: ClientRequest):
    """
    Synchronous credit risk scoring endpoint for single or small batch applications.
    Enriches application data via Feature Store, predicts default probability,
    assigns risk grades, and computes top-3 SHAP adverse action reason codes.
    """
    try:
        client_data = request.data
        is_single = isinstance(client_data, ClientApplication)

        applications = [client_data] if is_single else client_data
        input_df = pd.DataFrame([app_item.model_dump() for app_item in applications])

        enriched_df = app.state.feature_store.get_features(input_df)
        result_df = app.state.scoring_service.predict(enriched_df)

        # Log into drift monitoring buffer
        if hasattr(app.state, "drift_monitor"):
            probs = result_df["probability"].to_numpy()
            app.state.drift_monitor.record_inference(enriched_df, probs)

        result_records = result_df.to_dict(orient="records")
        prediction_output = result_records[0] if is_single else result_records

        return {
            "status": "success",
            "prediction": prediction_output,
        }
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error processing request: {str(e)}")


@app.post("/predict/batch/async", response_model=BatchTaskResponse, status_code=status.HTTP_202_ACCEPTED)
def predict_batch_async(request: ClientRequest, background_tasks: BackgroundTasks):
    """
    Asynchronous portfolio batch scoring endpoint for large client volumes.
    Prevents HTTP timeout issues by queueing background execution and returning a tracking Task ID.
    """
    try:
        client_data = request.data
        applications = [client_data] if isinstance(client_data, ClientApplication) else client_data
        app_dicts = [app_item.model_dump() for app_item in applications]

        task_id = str(uuid.uuid4())
        created_at = datetime.now(timezone.utc).isoformat()

        app.state.tasks[task_id] = {
            "task_id": task_id,
            "status": "queued",
            "total_records": len(app_dicts),
            "processed_records": 0,
            "created_at": created_at,
            "completed_at": None,
            "error": None,
            "results": None,
        }

        background_tasks.add_task(_execute_async_batch_scoring, task_id, app_dicts, app.state)

        return {
            "status": "queued",
            "task_id": task_id,
            "total_records": len(app_dicts),
            "created_at": created_at,
            "check_status_url": f"/tasks/{task_id}",
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error queuing async batch: {str(e)}")


@app.get("/tasks/{task_id}", response_model=TaskStatusResponse)
def get_task_status(task_id: str):
    """
    Retrieves the status, progress, and scoring results of an asynchronous batch job.
    """
    if task_id not in app.state.tasks:
        raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found.")
    return app.state.tasks[task_id]


@app.get("/metrics/drift")
def get_drift_metrics():
    """
    Returns real-time Population Stability Index (PSI) drift report computed over
    the live inference buffer against training baseline.
    """
    if not hasattr(app.state, "drift_monitor"):
        raise HTTPException(status_code=503, detail="Drift monitor is not initialized.")
    return app.state.drift_monitor.get_live_drift_report()


@app.post("/metrics/drift/evaluate")
def evaluate_batch_drift(request: ClientRequest):
    """
    Computes an on-demand Population Stability Index (PSI) drift assessment
    for an incoming batch of applications against the training baseline.
    """
    try:
        client_data = request.data
        applications = [client_data] if isinstance(client_data, ClientApplication) else client_data
        input_df = pd.DataFrame([app_item.model_dump() for app_item in applications])

        enriched_df = app.state.feature_store.get_features(input_df)
        result_df = app.state.scoring_service.predict(enriched_df)
        probs = result_df["probability"].to_numpy()

        report = app.state.drift_monitor.evaluate_batch(enriched_df, probs)
        return {
            "status": "success",
            "drift_report": report,
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error evaluating drift: {str(e)}")
