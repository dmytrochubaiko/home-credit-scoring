import os
import sys
import json
import time
import pandas as pd
from pathlib import Path
from pydantic import ValidationError

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Production.app import app, BASELINE_PATH, MODEL_PATH, STORE_PATH, predict_credit
from Production.drift import DriftMonitor
from Production.predict import CreditScoringService
from Production.feature_store import FeatureStore
from Production.schemas import ClientApplication, ClientRequest


def _load_sample_clients(valid_ids: list[int]) -> tuple[dict, dict]:
    """Load two client payloads from raw CSV if available, else from Data/ parquet."""
    csv_candidates = [
        ROOT_DIR / "Data" / "application_test.csv",
        ROOT_DIR.parent / "Датасети" / "Credit_Risk_Data" / "application_test.csv",
        ROOT_DIR / "Credit_Risk_Data" / "application_test.csv",
    ]
    csv_path = next((p for p in csv_candidates if p.exists()), None)

    if csv_path is not None:
        print(f"\n[Step 2] Reading real client data from {csv_path}...", flush=True)
        app_test = pd.read_csv(csv_path, nrows=50)
        c1 = {k: v for k, v in app_test[app_test["SK_ID_CURR"] == valid_ids[0]].iloc[0].to_dict().items() if pd.notna(v)}
        c2 = {k: v for k, v in app_test[app_test["SK_ID_CURR"] == valid_ids[1]].iloc[0].to_dict().items() if pd.notna(v)}
        return c1, c2

    data_dir = ROOT_DIR / "Data" if (ROOT_DIR / "Data" / "X_test_full.parquet").exists() else ROOT_DIR
    print(f"\n[Step 2] Reading real client data from {data_dir / 'X_test_full.parquet'}...", flush=True)
    x_test = pd.read_parquet(data_dir / "X_test_full.parquet")
    test_id = pd.read_parquet(data_dir / "test_id.parquet")["SK_ID_CURR"]
    x_test = x_test.copy()
    x_test["SK_ID_CURR"] = test_id.values

    allowed_fields = set(ClientApplication.model_fields.keys())
    c1_row = x_test[x_test["SK_ID_CURR"] == valid_ids[0]].iloc[0].to_dict()
    c2_row = x_test[x_test["SK_ID_CURR"] == valid_ids[1]].iloc[0].to_dict()
    c1 = {k: v for k, v in c1_row.items() if k in allowed_fields and pd.notna(v)}
    c2 = {k: v for k, v in c2_row.items() if k in allowed_fields and pd.notna(v)}
    return c1, c2

def run_verification():
    t_total = time.time()
    print("=" * 60)
    print("FASTAPI PRODUCTION INTEGRATION & INFERENCE VERIFICATION")
    print("=" * 60)

    # 1. Lifespan Loading
    print("\n[Step 1] Initializing Lifespan Components (Models & FeatureStore)...", flush=True)
    t0 = time.time()
    app.state.scoring_service = CreditScoringService(MODEL_PATH)
    app.state.feature_store = FeatureStore(STORE_PATH)
    app.state.drift_monitor = DriftMonitor(BASELINE_PATH)
    print(f"-> SUCCESS: Scoring Service & FeatureStore loaded in {time.time()-t0:.2f}s!")
    print(f"-> FeatureStore records: {len(app.state.feature_store.feature_store)} rows")
    print(f"-> LightGBM folds: {len(app.state.scoring_service.lgbm_folds)}")
    print(f"-> XGBoost folds: {len(app.state.scoring_service.xgb_folds)}")
    print(f"-> Meta Model: {type(app.state.scoring_service.meta_model).__name__}")

    # 2. Prepare client data
    valid_ids = app.state.feature_store.feature_store["SK_ID_CURR"].head(5).tolist()
    print(f"-> Using SK_ID_CURR from FeatureStore: {valid_ids[:3]}")
    client_1_raw, client_2_raw = _load_sample_clients(valid_ids)

    client_1 = ClientApplication(**client_1_raw)
    client_2 = ClientApplication(**client_2_raw)

    # 3. Single Client Prediction
    print("\n[Step 3] Testing Single Client POST /predict...", flush=True)
    req_single = ClientRequest(data=client_1)
    t0 = time.time()
    resp_single = predict_credit(req_single)
    single_duration = time.time() - t0
    print(f"-> Single Prediction computed in {single_duration:.4f}s ({single_duration*1000:.1f}ms):")
    print(json.dumps(resp_single, indent=2))
    assert resp_single["status"] == "success"
    assert resp_single["prediction"]["SK_ID_CURR"] == valid_ids[0]

    # 4. Batch Client Prediction
    print("\n[Step 4] Testing Batch Client POST /predict (2 clients)...", flush=True)
    req_batch = ClientRequest(data=[client_1, client_2])
    t0 = time.time()
    resp_batch = predict_credit(req_batch)
    batch_duration = time.time() - t0
    print(f"-> Batch Prediction computed in {batch_duration:.4f}s ({batch_duration*1000:.1f}ms):")
    print(json.dumps(resp_batch, indent=2))
    assert resp_batch["status"] == "success"
    assert len(resp_batch["prediction"]) == 2

    # 5. Schema Validation Error (Pydantic v2 - negative credit)
    print("\n[Step 5] Testing Pydantic v2 Validation on Invalid Data (AMT_CREDIT = -500)...", flush=True)
    try:
        invalid_data = {**client_1_raw, "AMT_CREDIT": -500}
        ClientApplication(**invalid_data)
        print("-> ERROR: Validation failed to raise!")
    except ValidationError as e:
        print("-> SUCCESS: Pydantic v2 caught error:")
        err_info = e.errors()[0]
        print(f"   Loc: {err_info['loc']}, Msg: {err_info['msg']}, Type: {err_info['type']}")

    # 6. Missing Required Field (SK_ID_CURR)
    print("\n[Step 6] Testing Missing Required Field (SK_ID_CURR)...", flush=True)
    try:
        missing_sk_id = {k: v for k, v in client_1_raw.items() if k != "SK_ID_CURR"}
        ClientApplication(**missing_sk_id)
        print("-> ERROR: Validation failed to raise!")
    except ValidationError as e:
        print("-> SUCCESS: Pydantic v2 caught error:")
        err_info = e.errors()[0]
        print(f"   Loc: {err_info['loc']}, Msg: {err_info['msg']}, Type: {err_info['type']}")

    print("\n" + "=" * 60)
    print(f"ALL TESTS COMPLETED SUCCESSFULLY IN {time.time()-t_total:.2f}s!")
    print("=" * 60)

if __name__ == "__main__":
    run_verification()
