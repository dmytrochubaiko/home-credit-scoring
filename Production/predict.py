import json
import os
import sys
import warnings
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn import set_config

# Filter SHAP UserWarning regarding LightGBM TreeExplainer output format
warnings.filterwarnings("ignore", category=UserWarning, module="shap")

set_config(transform_output="pandas")

from Production.pipeline import (
    CategoryAligner,
    CustomFeatureBuilder,
    car_age,
    fillna_category,
    fillna_col,
    fix_day_employed,
    to_category,
)

DEFAULT_CAT_COLS = frozenset({
    "NAME_CONTRACT_TYPE",
    "CODE_GENDER",
    "FLAG_OWN_CAR",
    "FLAG_OWN_REALTY",
    "NAME_TYPE_SUITE",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE",
    "OCCUPATION_TYPE",
    "WEEKDAY_APPR_PROCESS_START",
    "ORGANIZATION_TYPE",
    "FONDKAPREMONT_MODE",
    "HOUSETYPE_MODE",
    "WALLSMATERIAL_MODE",
    "EMERGENCYSTATE_MODE",
})

REASON_CODE_MAP = {
    "EXT_SOURCE_1": "Low External Credit Score (Bureau 1)",
    "EXT_SOURCE_2": "Low External Credit Score (Bureau 2)",
    "EXT_SOURCE_3": "Low External Credit Score (Bureau 3)",
    "EXT_SOURCE_PROD": "Low Composite External Credit Score",
    "PAYMENT_RATE": "High Annuity-to-Credit Payment Burden",
    "DAYS_EMPLOYED": "Short or Unstable Employment History",
    "DAYS_BIRTH": "Applicant Age Risk Profile",
    "AMT_CREDIT": "High Requested Credit Amount",
    "AMT_ANNUITY": "High Monthly Payment Amount",
    "INCOME_CREDIT_PERC": "Low Income-to-Loan Coverage Ratio",
    "ANNUITY_INCOME_PERC": "High Debt-to-Income (DTI) Ratio",
    "AMT_GOODS_PRICE": "Loan-to-Collateral Value Mismatch",
    "PCB_SK_DPD_DEF_MEAN": "Historical Delinquency on POS/Cash Loans",
    "BUREAU_DAYS_CREDIT_ENDDATE_MAX": "Extended Outstanding Bureau Credit Maturity",
    "BUREAU_DAYS_CREDIT_MAX": "Recent New Bureau Credit Inquiry/Opening",
    "MONTHLY_INCOME_TO_PREV_CREDIT": "Low Monthly Income relative to Previous Credit",
    "PREV_ANNUITY_TO_MONTHLY_INCOME": "High Previous Annuity relative to Monthly Income",
    "INCOME_PER_FAMILY_MEMBER": "Low Income per Dependent / Family Member",
}


class CreditScoringService:

  def __init__(self, model_dir: str):
    set_config(transform_output="pandas")
    self.lgbm_folds = joblib.load(os.path.join(model_dir, "lgbm_folds.joblib"))
    self.xgb_folds = joblib.load(os.path.join(model_dir, "xgb_folds.joblib"))
    self.meta_model = joblib.load(os.path.join(model_dir, "meta_model.joblib"))

    config_path = os.path.join(model_dir, "threshold_config.json")
    if os.path.exists(config_path):
      with open(config_path, "r", encoding="utf-8") as f:
        self.thresholds = json.load(f)
    else:
      self.thresholds = {
          "grade_a_max": 0.05,
          "grade_b_max": 0.15,
          "reject_cutoff": 0.30,
      }

    first_lgbm_fold = self.lgbm_folds[0]
    if hasattr(first_lgbm_fold, "steps"):
      self.preprocessor = first_lgbm_fold[:-1]
      estimator = first_lgbm_fold[-1]
    else:
      self.preprocessor = None
      estimator = first_lgbm_fold
    self.cat_cols = self._extract_categorical_columns()
    self.explainer = shap.TreeExplainer(estimator)

  def _extract_categorical_columns(self) -> set[str]:
    """Derive categorical feature names from the fitted preprocessor."""
    if self.preprocessor is None:
      return set(DEFAULT_CAT_COLS)

    col_transformer = None
    if hasattr(self.preprocessor, "named_steps"):
      col_transformer = self.preprocessor.named_steps.get("prep")
    elif hasattr(self.preprocessor, "transformers_"):
      col_transformer = self.preprocessor

    if col_transformer is None or not hasattr(col_transformer, "transformers_"):
      return set(DEFAULT_CAT_COLS)

    discovered = set()
    for name, trans, cols in col_transformer.transformers_:
      if name in ("cat_col", "tar_encd_col") or isinstance(
          trans, CategoryAligner
      ):
        if isinstance(cols, (list, tuple, set, pd.Index)):
          discovered.update(c for c in cols if isinstance(c, str))
    return discovered or set(DEFAULT_CAT_COLS)

  def sanitize_dtypes(self, df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in df.columns:
      if col not in self.cat_cols and (
          df[col].dtype == object or pd.api.types.is_string_dtype(df[col])
      ):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df

  def assign_risk_grade(self, probabilities: np.ndarray) -> np.ndarray:
    t_a = self.thresholds["grade_a_max"]
    t_b = self.thresholds["grade_b_max"]
    t_reject = self.thresholds["reject_cutoff"]

    conditions = [
        probabilities <= t_a,
        (probabilities > t_a) & (probabilities <= t_b),
        (probabilities > t_b) & (probabilities <= t_reject),
    ]
    choices = ["A_Low_Risk", "B_Medium_Risk", "C_High_Risk"]
    return np.select(conditions, choices, default="D_Reject")

  def _get_top_risk_factors(
      self, df_full: pd.DataFrame, top_k: int = 3
  ) -> list[list[str]]:
    if self.preprocessor is not None:
      X_transformed = self.preprocessor.transform(df_full)
    else:
      X_transformed = df_full

    feature_names = (
        list(X_transformed.columns)
        if hasattr(X_transformed, "columns")
        else list(df_full.columns)
    )

    raw_shap = self.explainer.shap_values(X_transformed)

    if isinstance(raw_shap, list):
      shap_matrix = np.array(raw_shap[1])
    elif raw_shap.ndim == 3:
      shap_matrix = raw_shap[:, :, 1]
    else:
      shap_matrix = raw_shap

    batch_reasons = []
    for row_values in shap_matrix:
      sorted_idx = np.argsort(row_values)[::-1]
      reasons = []
      for idx in sorted_idx:
        if row_values[idx] <= 0:
          break
        col_name = feature_names[idx]
        clean_col = col_name.split("__")[-1]
        reason_desc = REASON_CODE_MAP.get(clean_col, REASON_CODE_MAP.get(col_name, clean_col.replace("_", " ").title()))
        reasons.append(reason_desc)
        if len(reasons) == top_k:
          break
      batch_reasons.append(reasons)

    return batch_reasons

  def predict(self, df: pd.DataFrame) -> pd.DataFrame:
    df = self.sanitize_dtypes(df)

    lgbm_preds = np.mean(
        [model.predict_proba(df)[:, 1] for model in self.lgbm_folds], axis=0
    )
    xgb_preds = np.mean(
        [model.predict_proba(df)[:, 1] for model in self.xgb_folds], axis=0
    )
    X_meta = np.column_stack([lgbm_preds, xgb_preds])
    final_probs = self.meta_model.predict_proba(X_meta)[:, 1]
    risk_grades = self.assign_risk_grade(final_probs)
    top_risk_factors = self._get_top_risk_factors(df, top_k=3)

    result = pd.DataFrame({
        "probability": np.round(final_probs, 4),
        "risk_grade": risk_grades,
        "lgbm_prob": np.round(lgbm_preds, 4),
        "xgb_prob": np.round(xgb_preds, 4),
        "top_risk_factors": top_risk_factors,
    })
    if "SK_ID_CURR" in df.columns:
      result.insert(0, "SK_ID_CURR", df["SK_ID_CURR"].values)
    return result