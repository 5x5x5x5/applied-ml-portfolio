"""Reproducible benchmark for BiomarkerDash anomaly & trend detection."""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from biomarker_dash.models.anomaly_detector import AnomalyDetector
from biomarker_dash.models.trend_analyzer import TrendAnalyzer
from biomarker_dash.schemas import BiomarkerReading, BiomarkerType


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(42)
    y_true: list[int] = []
    y_score: list[float] = []
    y_pred: list[int] = []

    # Evaluate across 20 patient trajectories (each: 25 normal baseline + 15 mixed normal/shift/spike)
    for pid in range(20):
        det = AnomalyDetector()
        base_t = datetime(2026, 1, 1)
        for i in range(25):
            r = BiomarkerReading(
                patient_id=f"P{pid:02d}",
                biomarker_type=BiomarkerType.GLUCOSE,
                value=float(84.0 + rng.normal(0, 1.5)),
                unit="mg/dL",
                timestamp=base_t + timedelta(hours=i),
            )
            det.detect(r)

        # Even patients: subtle sustained shift (+4.5 mg/dL) + occasional spike
        # Odd patients: stationary normal control
        is_shifted_patient = pid % 2 == 0
        for j in range(15):
            if is_shifted_patient:
                val = float(88.5 + rng.normal(0, 1.2))
                if j == 10:
                    val = 115.0  # acute spike
                label = 1
            else:
                val = float(84.0 + rng.normal(0, 1.5))
                label = 0
            r = BiomarkerReading(
                patient_id=f"P{pid:02d}",
                biomarker_type=BiomarkerType.GLUCOSE,
                value=val,
                unit="mg/dL",
                timestamp=base_t + timedelta(hours=25 + j),
            )
            res = det.detect(r)
            y_true.append(label)
            y_score.append(res.anomaly_score)
            y_pred.append(1 if res.is_anomaly else 0)

    # Trend robustness: 100 corrupted linear trajectories with 1 artifact outlier
    ols_errs = []
    ts_errs = []
    x = np.arange(20, dtype=np.float64)
    for _ in range(100):
        true_slope = float(rng.uniform(0.2, 1.0))
        y = 80.0 + true_slope * x + rng.normal(0, 0.5, size=20)
        y[int(rng.integers(0, 20))] += float(rng.choice([-1, 1]) * 80.0)
        ols_s, _, _ = TrendAnalyzer._linear_fit(x, y)
        ts_s, _ = TrendAnalyzer.theil_sen_fit(x, y)
        ols_errs.append(abs(ols_s - true_slope))
        ts_errs.append(abs(ts_s - true_slope))

    output = {
        "anomaly_detection_trajectory_eval": {
            "n_patients": 20,
            "n_scored_readings": len(y_true),
            "roc_auc": round(float(roc_auc_score(y_true, y_score)), 4),
            "pr_auc": round(float(average_precision_score(y_true, y_score)), 4),
            "f1": round(float(f1_score(y_true, y_pred)), 4),
        },
        "robust_trend_estimation_with_artifact": {
            "ols_mean_abs_slope_error": round(float(np.mean(ols_errs)), 4),
            "theil_sen_mean_abs_slope_error": round(float(np.mean(ts_errs)), 4),
            "error_reduction_factor": round(float(np.mean(ols_errs) / max(np.mean(ts_errs), 1e-9)), 2),
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }

    out_path = Path(__file__).resolve().parent.parent / "benchmarks" / "results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
