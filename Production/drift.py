import json
import os
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


class DriftMonitor:
    """
    Production-grade Population Stability Index (PSI) & Data Drift Monitor for Fintech.
    Tracks distribution shifts in model scores (probability of default) and key credit risk features.

    Industry standard PSI benchmarks:
      - PSI < 0.10: Stable / Green (no significant shift)
      - 0.10 <= PSI < 0.25: Moderate shift / Yellow (monitor closely)
      - PSI >= 0.25: Critical Drift / Red (trigger model retraining or investigation)
    """

    def __init__(self, baseline_path: Optional[str] = None):
        if baseline_path is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            baseline_path = os.path.join(base_dir, "Models", "drift_baseline.json")

        self.baseline_path = baseline_path
        self.baseline: Dict[str, Any] = {}
        if os.path.exists(baseline_path):
            with open(baseline_path, "r", encoding="utf-8") as f:
                self.baseline = json.load(f)

        # Sliding window buffer for live inference monitoring
        self._live_scores: List[float] = []
        self._live_features: List[Dict[str, float]] = []
        self.max_buffer_size = 5000

    @staticmethod
    def calculate_psi(
        actual: np.ndarray,
        bin_edges: List[float],
        expected_proportions: List[float],
        epsilon: float = 1e-4,
    ) -> float:
        """
        Calculates Population Stability Index (PSI) given actual observations and reference quantiles.
        """
        valid_actual = actual[~np.isnan(actual)]
        if len(valid_actual) == 0:
            return 0.0

        # Clip edge limits to cover out-of-range observations
        edges = np.array(bin_edges, dtype=float)
        edges[0] = -np.inf
        edges[-1] = np.inf

        counts, _ = np.histogram(valid_actual, bins=edges)
        actual_proportions = (counts / len(valid_actual)).tolist()

        psi = 0.0
        for act_p, exp_p in zip(actual_proportions, expected_proportions):
            # Apply epsilon smoothing to prevent division by zero or log of zero
            act_p_adj = max(act_p, epsilon)
            exp_p_adj = max(exp_p, epsilon)
            psi += (act_p_adj - exp_p_adj) * np.log(act_p_adj / exp_p_adj)

        return float(round(psi, 4))

    def evaluate_feature_drift(self, feature_name: str, values: np.ndarray) -> Dict[str, Any]:
        """
        Computes drift statistics for a single feature against the stored baseline.
        """
        if feature_name not in self.baseline:
            return {
                "feature": feature_name,
                "status": "NOT_MONITORED",
                "psi": None,
                "detail": "No reference baseline found.",
            }

        ref = self.baseline[feature_name]
        bin_edges = ref["bin_edges"]
        expected_props = ref["expected_proportions"]

        psi_val = self.calculate_psi(values, bin_edges, expected_props)

        if psi_val < 0.10:
            status = "STABLE"
            risk_color = "GREEN"
        elif psi_val < 0.25:
            status = "MODERATE_SHIFT"
            risk_color = "YELLOW"
        else:
            status = "DRIFT_DETECTED"
            risk_color = "RED"

        return {
            "feature": feature_name,
            "psi": psi_val,
            "status": status,
            "risk_color": risk_color,
            "sample_size": int(len(values)),
        }

    def evaluate_batch(
        self,
        df: pd.DataFrame,
        probabilities: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Evaluates drift across all monitored features and predicted default probabilities.
        """
        report: Dict[str, Any] = {
            "overall_status": "STABLE",
            "features": {},
            "metrics_summary": {
                "total_monitored": 0,
                "stable_count": 0,
                "warning_count": 0,
                "drift_count": 0,
            },
        }

        # 1. Score drift
        if probabilities is not None and "default_probability" in self.baseline:
            score_res = self.evaluate_feature_drift("default_probability", np.array(probabilities))
            report["score_drift"] = score_res
            report["metrics_summary"]["total_monitored"] += 1
            if score_res["status"] == "DRIFT_DETECTED":
                report["metrics_summary"]["drift_count"] += 1
            elif score_res["status"] == "MODERATE_SHIFT":
                report["metrics_summary"]["warning_count"] += 1
            else:
                report["metrics_summary"]["stable_count"] += 1

        # 2. Features drift
        for feature_name in self.baseline:
            if feature_name == "default_probability":
                continue
            if feature_name in df.columns:
                vals = df[feature_name].dropna().to_numpy()
                if len(vals) > 0:
                    feat_res = self.evaluate_feature_drift(feature_name, vals)
                    report["features"][feature_name] = feat_res
                    report["metrics_summary"]["total_monitored"] += 1
                    if feat_res["status"] == "DRIFT_DETECTED":
                        report["metrics_summary"]["drift_count"] += 1
                    elif feat_res["status"] == "MODERATE_SHIFT":
                        report["metrics_summary"]["warning_count"] += 1
                    else:
                        report["metrics_summary"]["stable_count"] += 1

        if report["metrics_summary"]["drift_count"] > 0:
            report["overall_status"] = "DRIFT_DETECTED"
        elif report["metrics_summary"]["warning_count"] > 0:
            report["overall_status"] = "WARNING"
        else:
            report["overall_status"] = "STABLE"

        return report

    def record_inference(self, df: pd.DataFrame, probabilities: np.ndarray):
        """
        Records scored records into live buffer for continuous real-time monitoring.
        """
        probs_list = probabilities.tolist() if isinstance(probabilities, np.ndarray) else list(probabilities)
        self._live_scores.extend(probs_list)
        if len(self._live_scores) > self.max_buffer_size:
            self._live_scores = self._live_scores[-self.max_buffer_size :]

        # Record monitored feature values
        monitored_cols = [c for c in self.baseline if c != "default_probability" and c in df.columns]
        if monitored_cols:
            records = df[monitored_cols].to_dict(orient="records")
            self._live_features.extend(records)
            if len(self._live_features) > self.max_buffer_size:
                self._live_features = self._live_features[-self.max_buffer_size :]

    def get_live_drift_report(self, min_samples: int = 1) -> Dict[str, Any]:
        """
        Returns drift evaluation over accumulated live inference buffer.
        Set min_samples >= 30 in production to avoid small-sample false drift alerts.
        """
        if not self._live_scores:
            return {
                "overall_status": "NO_DATA",
                "message": "No live inferences recorded yet.",
                "buffer_size": 0,
            }

        if len(self._live_scores) < min_samples:
            return {
                "overall_status": "INSUFFICIENT_DATA",
                "message": f"Collected {len(self._live_scores)}/{min_samples} samples.",
                "buffer_size": len(self._live_scores),
            }

        live_df = pd.DataFrame(self._live_features) if self._live_features else pd.DataFrame()
        live_probs = np.array(self._live_scores)
        report = self.evaluate_batch(live_df, live_probs)
        report["buffer_size"] = len(self._live_scores)
        return report