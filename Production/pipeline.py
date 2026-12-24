import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin


def fillna_col(df):
    return df.fillna(0)


def to_category(df):
    return df.astype("category")


def fillna_category(df):
    return df.fillna("None")


def car_age(df):
    return df.fillna(-1)


def fix_day_employed(df):
    df = df.copy()
    if "DAYS_EMPLOYED" in df.columns:
        df["DE_ANOM"] = (df["DAYS_EMPLOYED"] == 365243).astype(int)
        df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace({365243: np.nan})
    return df


class CategoryAligner(OneToOneFeatureMixin, BaseEstimator, TransformerMixin):
    """Align categorical columns to the training CategoricalDtype schema.

    Learns sorted non-null category values per column during fit(). During
    transform(), keeps missing values as NaN and maps any unseen category
    to NaN so tree-based models (LightGBM / XGBoost) route them via their
    learned missing-value branch without raising unseen-category errors.
    """

    def fit(self, X, y=None):
        df = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(df.columns, dtype=object)
        self.n_features_in_ = df.shape[1]
        self.categories_ = {}
        for col in df.columns:
            non_null = df[col].dropna().astype(str)
            unique_cats = pd.Index(sorted(non_null.unique()), dtype="object")
            self.categories_[col] = pd.CategoricalDtype(
                categories=unique_cats, ordered=False
            )
        return self

    def transform(self, X):
        df = pd.DataFrame(X).copy()
        for col, cat_dtype in self.categories_.items():
            if col not in df.columns:
                df[col] = pd.Series(
                    pd.Categorical([np.nan] * len(df), dtype=cat_dtype),
                    index=df.index,
                )
            else:
                series_obj = pd.Series(np.nan, index=df.index, dtype=object)
                valid_mask = ~df[col].isna()
                if valid_mask.any():
                    series_obj.loc[valid_mask] = df.loc[valid_mask, col].astype(str)
                # Mask unseen values to NaN before Categorical construction to avoid Pandas4Warning
                series_obj = series_obj.where(
                    series_obj.isin(cat_dtype.categories), np.nan
                )
                df[col] = pd.Categorical(series_obj, dtype=cat_dtype)
        return df

class CustomFeatureBuilder(BaseEstimator, TransformerMixin):
    def __init__(self, ext_cols=None, fallback_value=0.5):
        self.ext_cols = ext_cols or ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
        self.fallback_value = fallback_value

    def fit(self, X, y=None):
        self.ext_medians_ = {}
        for col in self.ext_cols:
            if col in X.columns:
                med = X[col].median()
                self.ext_medians_[col] = float(med) if pd.notna(med) else self.fallback_value
            else:
                self.ext_medians_[col] = self.fallback_value
        return self

    def transform(self, X):
        df = X.copy()

        # Defensively handle missing columns with standard defaults
        income = df["AMT_INCOME_TOTAL"] if "AMT_INCOME_TOTAL" in df.columns else pd.Series(0.0, index=df.index)
        monthly_income = income.fillna(0.0) / 12.0

        prev_credit = df["PREV_AMT_CREDIT_MEAN"] if "PREV_AMT_CREDIT_MEAN" in df.columns else pd.Series(0.0, index=df.index)
        df["MONTHLY_INCOME_TO_PREV_CREDIT"] = monthly_income / (prev_credit.fillna(0.0) + 1.0)

        prev_annuity = df["PREV_AMT_ANNUITY_MEAN"] if "PREV_AMT_ANNUITY_MEAN" in df.columns else pd.Series(0.0, index=df.index)
        df["PREV_ANNUITY_TO_MONTHLY_INCOME"] = prev_annuity.fillna(0.0) / (monthly_income + 1.0)

        fam_members = df["CNT_FAM_MEMBERS"] if "CNT_FAM_MEMBERS" in df.columns else pd.Series(1.0, index=df.index)
        fix_member = fam_members.fillna(1.0).replace(0, 1.0)
        df["INCOME_PER_FAMILY_MEMBER"] = income.fillna(0.0) / fix_member

        ext_cols_present = [c for c in self.ext_cols if c in df.columns]
        if ext_cols_present:
            df["EXT_SOURCE_MIN"] = df[ext_cols_present].min(axis=1)
            df["EXT_SOURCE_MEAN"] = df[ext_cols_present].mean(axis=1)
            df["EXT_SOURCE_MAX"] = df[ext_cols_present].max(axis=1)
            df["EXT_SOURCE_STD"] = df[ext_cols_present].std(axis=1).fillna(0.0)
            df["EXT_SOURCE_COUNT"] = df[ext_cols_present].notnull().sum(axis=1)
        else:
            df["EXT_SOURCE_MIN"] = np.nan
            df["EXT_SOURCE_MEAN"] = np.nan
            df["EXT_SOURCE_MAX"] = np.nan
            df["EXT_SOURCE_STD"] = 0.0
            df["EXT_SOURCE_COUNT"] = 0

        for col in self.ext_cols:
            if col not in df.columns:
                df[col] = self.ext_medians_.get(col, self.fallback_value)

        e1 = df["EXT_SOURCE_1"].fillna(self.ext_medians_.get("EXT_SOURCE_1", self.fallback_value))
        e2 = df["EXT_SOURCE_2"].fillna(self.ext_medians_.get("EXT_SOURCE_2", self.fallback_value))
        e3 = df["EXT_SOURCE_3"].fillna(self.ext_medians_.get("EXT_SOURCE_3", self.fallback_value))
        df["EXT_SOURCE_PROD"] = e1 * e2 * e3

        prev_max = df["PREV_DAYS_DECISION_MAX"] if "PREV_DAYS_DECISION_MAX" in df.columns else pd.Series(0.0, index=df.index)
        prev_min = df["PREV_DAYS_DECISION_MIN"] if "PREV_DAYS_DECISION_MIN" in df.columns else pd.Series(0.0, index=df.index)
        df["PREV_DAYS_DECISION_SPAN"] = prev_max.fillna(0.0) - prev_min.fillna(0.0)

        bureau_max = df["BUREAU_DAYS_CREDIT_MAX"] if "BUREAU_DAYS_CREDIT_MAX" in df.columns else pd.Series(0.0, index=df.index)
        bureau_min = df["BUREAU_DAYS_CREDIT_MIN"] if "BUREAU_DAYS_CREDIT_MIN" in df.columns else pd.Series(0.0, index=df.index)
        df["BUREAU_DAYS_CREDIT_SPAN"] = bureau_max.fillna(0.0) - bureau_min.fillna(0.0)

        return df
