"""Tests verifying SRM detection, CUPED variance reduction, and mSPRT Type-I error control."""

from __future__ import annotations

import numpy as np

from model_lab.analysis.statistical_engine import StatisticalEngine


class TestAdvancedExperimentStats:
    def test_srm_detects_traffic_skew_and_passes_balanced(self) -> None:
        eng = StatisticalEngine()
        ok = eng.check_sample_ratio_mismatch([5010, 4990], [0.5, 0.5])
        bad = eng.check_sample_ratio_mismatch([5300, 4700], [0.5, 0.5])
        assert ok["srm_detected"] is False
        assert bad["srm_detected"] is True

    def test_cuped_reduces_variance_by_r_squared(self) -> None:
        rng = np.random.default_rng(7)
        eng = StatisticalEngine()
        xc = rng.normal(0, 1, 2000)
        xt = rng.normal(0, 1, 2000)
        yc = 0.8 * xc + 0.6 * rng.normal(0, 1, 2000)
        yt = 0.1 + 0.8 * xt + 0.6 * rng.normal(0, 1, 2000)
        res = eng.cuped_ttest(yc, yt, xc, xt)
        assert 55.0 < res["variance_reduction_pct"] < 72.0  # r^2 = 0.64 -> 64%
        assert res["cuped_result"].p_value < res["raw_result"].p_value

    def test_msprt_controls_peeking_fpr_under_null(self) -> None:
        rng = np.random.default_rng(99)
        eng = StatisticalEngine()
        fps = 0
        for _ in range(200):
            c = rng.normal(0, 1, 300)
            t = rng.normal(0, 1, 300)
            if any(
                eng.msprt_test(c[:n], t[:n], tau_sq=0.05, alpha=0.05)["is_significant"]
                for n in (50, 100, 150, 200, 250, 300)
            ):
                fps += 1
        assert fps / 200 <= 0.06
