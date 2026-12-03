"""Tests verifying masking-free anomaly scoring, CUSUM drift detection, and robust trends."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np

from biomarker_dash.models.anomaly_detector import AnomalyDetector
from biomarker_dash.models.trend_analyzer import TrendAnalyzer
from biomarker_dash.schemas import BiomarkerReading, BiomarkerType


def _mk(val: float, idx: int, bm: BiomarkerType = BiomarkerType.GLUCOSE) -> BiomarkerReading:
    return BiomarkerReading(
        patient_id="P_SCI",
        biomarker_type=bm,
        value=val,
        unit="mg/dL",
        timestamp=datetime(2026, 1, 1) + timedelta(hours=idx),
    )


class TestBiomarkerScientificValidity:
    def test_no_masking_on_extreme_spike_at_n10(self) -> None:
        det = AnomalyDetector()
        # 10 tightly stable readings around 85 +/- 0.5
        for i in range(10):
            det.detect(_mk(85.0 + (0.5 if i % 2 == 0 else -0.5), i))
        # Submit 95.0 (still inside normal range [70, 100], but 20-sigma above patient baseline!)
        res = det.detect(_mk(95.0, 10))
        assert res.is_anomaly
        assert res.detection_method in ("zscore", "cusum")

    def test_cusum_detects_subtle_sustained_shift_inside_normal_range(self) -> None:
        det = AnomalyDetector()
        rng = np.random.default_rng(42)
        for i in range(25):
            det.detect(_mk(float(82.0 + rng.normal(0, 1.0)), i))
        # Subtle +2.0 mg/dL sustained shift (still well inside [70, 100])
        detected = False
        for j in range(15):
            res = det.detect(_mk(float(84.2 + rng.normal(0, 0.5)), 25 + j))
            if res.is_anomaly and res.detection_method in ("cusum", "zscore"):
                detected = True
                break
        assert detected

    def test_theil_sen_resists_single_artifact_spike_unlike_ols(self) -> None:
        x = np.arange(20, dtype=np.float64)
        y = 80.0 + 0.5 * x
        y_corrupted = y.copy()
        y_corrupted[-1] = 250.0  # Single lab artifact at the end
        ols_slope, _, _ = TrendAnalyzer._linear_fit(x, y_corrupted)
        ts_slope, _ = TrendAnalyzer.theil_sen_fit(x, y_corrupted)
        tau, p_val = TrendAnalyzer.mann_kendall_test(y_corrupted)
        assert abs(ts_slope - 0.5) < 0.05
        assert abs(ols_slope - 0.5) > abs(ts_slope - 0.5) * 5
        assert tau > 0.9 and p_val < 0.001
