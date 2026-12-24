import json
import os
from pathlib import Path
import sys
import time
import joblib
import numpy as np
import pandas as pd

from scipy.stats import ks_2samp
from sklearn import set_config
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from category_encoders import TargetEncoder
import lightgbm as lgb
import xgboost as xgb

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
  sys.path.insert(0, str(ROOT_DIR))

# Strictly import custom transformers from Production.pipeline for clean serialization
from Production.pipeline import (
    CategoryAligner,
    CustomFeatureBuilder,
    car_age,
    fillna_col,
    fix_day_employed,
)

set_config(transform_output="pandas")


def evaluate_banking_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, model_name: str
) -> dict:
  """Compute key banking credit scoring metrics (ROC-AUC, Gini, KS-Score)."""
  y_true_arr = np.asarray(y_true)
  y_prob_arr = np.asarray(y_prob)

  auc = roc_auc_score(y_true_arr, y_prob_arr)
  gini = 2 * auc - 1

  probs_default = y_prob_arr[y_true_arr == 1]
  probs_non_default = y_prob_arr[y_true_arr == 0]
  ks_stat, _ = ks_2samp(probs_default, probs_non_default)

  return {
      "Model": model_name,
      "ROC-AUC": round(float(auc), 5),
      "Gini (%)": round(float(gini * 100), 2),
      "KS-Score (%)": round(float(ks_stat * 100), 2),
  }


def main():
  data_dir = (
      ROOT_DIR / "Data"
      if (ROOT_DIR / "Data" / "X_train_full.parquet").exists()
      else ROOT_DIR
  )
  print(f"Loading data for training from {data_dir}...", flush=True)
  X_train_full = pd.read_parquet(data_dir / "X_train_full.parquet")
  y_train = pd.read_parquet(data_dir / "y_train.parquet")["TARGET"]
  X_test_full = pd.read_parquet(data_dir / "X_test_full.parquet")
  test_id = pd.read_parquet(data_dir / "test_id.parquet")["SK_ID_CURR"]
  print(
      f"X_train_full shape: {X_train_full.shape}, X_test_full shape:"
      f" {X_test_full.shape}",
      flush=True,
  )

  skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

  pcb_cols = [col for col in X_train_full if col.startswith("PREV_")]
  bereua_cols = [
      col
      for col in X_train_full
      if col.startswith("BUREAU_") and not col.startswith("BUREAU_BB_")
  ]
  custom_fill_na_cols = pcb_cols + bereua_cols

  cat_cols_list = sorted(
      X_train_full.select_dtypes(
          include=["string", "object", "category"]
      ).columns
  )

  num_zero_transform = FunctionTransformer(fillna_col)
  cat_aligner = CategoryAligner()
  fill_car_age = FunctionTransformer(car_age)
  fix_de = FunctionTransformer(fix_day_employed)

  te_cols = ["OCCUPATION_TYPE", "ORGANIZATION_TYPE"]
  target_encoder_step = TargetEncoder(
      smoothing=10.0,
      handle_missing="value",
      handle_unknown="value",
  )

  preprocessor = ColumnTransformer(
      transformers=[
          ("tar_encd_col", target_encoder_step, te_cols),
          ("cat_col", cat_aligner, cat_cols_list),
          ("custom_col", num_zero_transform, custom_fill_na_cols),
      ],
      remainder="passthrough",
  )

  # Check CUDA support for XGBoost
  use_cuda = False
  try:
    clf_test = xgb.XGBClassifier(
        tree_method="hist", device="cuda", n_estimators=1
    )
    clf_test.fit(np.array([[1, 2], [3, 4]]), np.array([0, 1]))
    use_cuda = True
    print("XGBoost CUDA acceleration is active for fast training.", flush=True)
  except Exception as e:
    print(f"XGBoost CUDA check failed ({e}), using CPU.", flush=True)
    use_cuda = False

  xgb_train_device = "cuda" if use_cuda else "cpu"

  model_lgbm = Pipeline([
      ("custom_feature", CustomFeatureBuilder()),
      ("de_fix", fix_de),
      ("prep", preprocessor),
      ("LGBM", lgb.LGBMClassifier(random_state=17, n_jobs=4, verbose=-1)),
  ])

  model_xgb = Pipeline([
      ("custom_feature", CustomFeatureBuilder()),
      ("de_fix", fix_de),
      ("prep", preprocessor),
      (
          "XGBoost",
          xgb.XGBClassifier(
              tree_method="hist",
              device=xgb_train_device,
              random_state=17,
              verbosity=0,
              enable_categorical=True,
              eval_metric="auc",
          ),
      ),
  ])

  params_path = ROOT_DIR / "best_params.json"
  with open(params_path, "r", encoding="utf-8") as f:
    best_params = json.load(f)

  best_params_lgbm = best_params["params"]["lgbm"]
  best_params_xgb = best_params["params"]["xgb"]

  # --- Train LightGBM Folds ---
  print("\nStarting LightGBM 5-fold training...", flush=True)
  start_t = time.time()
  oof_result_lgbm = np.zeros(len(X_train_full))
  test_result_lgbm = np.zeros(len(X_test_full))
  model_list_lgbm = []

  for fold, (train_idx, val_idx) in enumerate(
      skf.split(X_train_full, y_train), 1
  ):
    fold_start = time.time()
    X_tr, y_tr = X_train_full.iloc[train_idx], y_train.iloc[train_idx]
    X_val, y_val = X_train_full.iloc[val_idx], y_train.iloc[val_idx]

    fold_model = clone(model_lgbm)
    fold_model.set_params(
        **{f"LGBM__{k}": v for k, v in best_params_lgbm.items()}
    )
    fold_model.fit(X_tr, y_tr)

    val_preds = fold_model.predict_proba(X_val)[:, 1]
    oof_result_lgbm[val_idx] = val_preds

    fold_auc = roc_auc_score(y_val, val_preds)
    print(
        f"LGBM Fold {fold}/5 | ROC-AUC: {fold_auc:.5f}"
        f" ({time.time() - fold_start:.1f}s)",
        flush=True,
    )

    test_preds = fold_model.predict_proba(X_test_full)[:, 1]
    test_result_lgbm += test_preds / skf.n_splits
    model_list_lgbm.append(fold_model)

  overall_lgbm_auc = roc_auc_score(y_train, oof_result_lgbm)
  print(
      f"Overall LGBM OOF ROC-AUC: {overall_lgbm_auc:.5f} (Total:"
      f" {time.time() - start_t:.1f}s)",
      flush=True,
  )

  # --- Train XGBoost Folds ---
  print("\nStarting XGBoost 5-fold training...", flush=True)
  start_t = time.time()
  oof_result_xgb = np.zeros(len(X_train_full))
  test_result_xgb = np.zeros(len(X_test_full))
  model_xgb_list = []

  for fold, (train_idx, val_idx) in enumerate(
      skf.split(X_train_full, y_train), 1
  ):
    fold_start = time.time()
    X_tr, y_tr = X_train_full.iloc[train_idx], y_train.iloc[train_idx]
    X_val, y_val = X_train_full.iloc[val_idx], y_train.iloc[val_idx]

    fold_model = clone(model_xgb)
    fold_model.set_params(
        **{f"XGBoost__{k}": v for k, v in best_params_xgb.items()}
    )
    fold_model.fit(X_tr, y_tr)

    val_preds = fold_model.predict_proba(X_val)[:, 1]
    oof_result_xgb[val_idx] = val_preds

    fold_auc = roc_auc_score(y_val, val_preds)
    print(
        f"XGB Fold {fold}/5 | ROC-AUC: {fold_auc:.5f}"
        f" ({time.time() - fold_start:.1f}s)",
        flush=True,
    )

    test_preds = fold_model.predict_proba(X_test_full)[:, 1]
    test_result_xgb += test_preds / skf.n_splits

    # Set device to cpu for portable production inference
    fold_model.set_params(XGBoost__device="cpu")
    model_xgb_list.append(fold_model)

  overall_xgb_auc = roc_auc_score(y_train, oof_result_xgb)
  print(
      f"Overall XGBoost OOF ROC-AUC: {overall_xgb_auc:.5f} (Total:"
      f" {time.time() - start_t:.1f}s)",
      flush=True,
  )

  # --- Train Stacking Meta-Model ---
  print(
      "\nTraining Stacking Meta-Model (Logistic Regression)...", flush=True
  )
  X_meta_train = np.column_stack([oof_result_lgbm, oof_result_xgb])
  X_meta_test = np.column_stack([test_result_lgbm, test_result_xgb])

  meta_model = LogisticRegression(C=1.0, solver="lbfgs", random_state=17)
  meta_model.fit(X_meta_train, y_train)

  meta_oof_predict = meta_model.predict_proba(X_meta_train)[:, 1]
  meta_test_predict = meta_model.predict_proba(X_meta_test)[:, 1]

  # --- OOF Banking Validation Report ---
  metrics_records = [
      evaluate_banking_metrics(y_train, oof_result_lgbm, "LightGBM (5-Fold OOF)"),
      evaluate_banking_metrics(y_train, oof_result_xgb, "XGBoost (5-Fold OOF)"),
      evaluate_banking_metrics(
          y_train, meta_oof_predict, "Stacking Meta-Model (Final OOF)"
      ),
  ]
  metrics_report = pd.DataFrame(metrics_records)
  print("\n=== OOF Banking Validation Report ===", flush=True)
  print(metrics_report.to_string(index=False), flush=True)

  # Risk grading
  conditions = [
      meta_test_predict <= 0.05,
      (meta_test_predict > 0.05) & (meta_test_predict <= 0.15),
      (meta_test_predict > 0.15) & (meta_test_predict <= 0.30),
  ]
  choices = ["A_Low_Risk", "B_Medium_Risk", "C_High_Risk"]
  risk_grade = np.select(conditions, choices, default="D_Reject")

  # Save models and metrics
  models_dir = ROOT_DIR / "Models"
  models_dir.mkdir(parents=True, exist_ok=True)

  meta_model_path = models_dir / "meta_model.joblib"
  lgbm_path = models_dir / "lgbm_folds.joblib"
  xgb_path = models_dir / "xgb_folds.joblib"
  metrics_path = models_dir / "metrics.json"

  print(f"\nSaving newly trained artifacts to {models_dir}...", flush=True)
  joblib.dump(meta_model, meta_model_path)
  joblib.dump(model_list_lgbm, lgbm_path, compress=3)
  joblib.dump(model_xgb_list, xgb_path, compress=3)
  with open(metrics_path, "w", encoding="utf-8") as f:
    json.dump(metrics_records, f, indent=2)
  print(
      "All models and metrics serialized cleanly with Production.pipeline"
      " references!",
      flush=True,
  )

  # Save submission
  submission = pd.DataFrame({
      "SK_ID_CURR": test_id,
      "TARGET": meta_test_predict,
      "RISK_GRADE": risk_grade,
  })
  sub_path = ROOT_DIR / "final_credit_decisions.csv"
  submission.to_csv(sub_path, index=False)
  print(f"Final predictions saved to {sub_path}", flush=True)

  meta_oof_df = pd.DataFrame({
      "TARGET": y_train.values,
      "AMT_CREDIT": X_train_full["AMT_CREDIT"].values,
      "oof_prob": meta_oof_predict,
  })
  meta_oof_path = models_dir / "meta_oof_predictions.parquet"
  meta_oof_df.to_parquet(meta_oof_path, index=False)
  print(f"OOF predictions saved to {meta_oof_path}", flush=True)

if __name__ == "__main__":
  main()