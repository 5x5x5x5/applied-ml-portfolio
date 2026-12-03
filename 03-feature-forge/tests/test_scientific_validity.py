"""Tests verifying statistical drift validity: shared-bin PSI, Wasserstein, Energy, and BH-FDR."""

from __future__ import annotations

import numpy as np

from feature_forge.drift.feature_drift_detector import FeatureDriftDetector


class TestDriftStatisticalValidity:
    def test_psi_from_samples_detects_pure_translation_shift(self) -> None:
        rng = np.random.default_rng(42)
        base = rng.normal(0.0, 1.0, size=2000)
        shifted = rng.normal(2.0, 1.0, size=2000)
        psi_null = FeatureDriftDetector.compute_psi_from_samples(base, rng.normal(0.0, 1.0, size=2000))
        psi_shift = FeatureDriftDetector.compute_psi_from_samples(base, shifted)
        assert psi_null < 0.05
        assert psi_shift > 1.0

    def test_wasserstein_and_energy_distance_monotonic(self) -> None:
        rng = np.random.default_rng(123)
        base = rng.normal(10.0, 2.0, size=1000)
        small = rng.normal(10.5, 2.0, size=1000)
        large = rng.normal(13.0, 2.0, size=1000)
        assert FeatureDriftDetector.wasserstein_drift(base, large) > FeatureDriftDetector.wasserstein_drift(base, small)
        assert FeatureDriftDetector.energy_distance_drift(base, large) > FeatureDriftDetector.energy_distance_drift(base, small)

    def test_benjamini_hochberg_fdr_control(self) -> None:
        # 2 true signals + 18 null p-values
        pvals = [0.0005, 0.002] + [0.04, 0.12, 0.25, 0.4, 0.55, 0.7, 0.85, 0.95] * 2 + [0.5, 0.6]
        qvals = FeatureDriftDetector.apply_benjamini_hochberg(pvals)
        assert qvals[0] < 0.05
        assert qvals[1] < 0.05
        # Borderline 0.04 among 20 tests must NOT survive BH-FDR at 0.05
        assert qvals[2] > 0.05
