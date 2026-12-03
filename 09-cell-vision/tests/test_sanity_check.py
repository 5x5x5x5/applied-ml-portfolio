"""Tests for Adebayo Grad-CAM parameter randomization sanity check and ECE calibration."""

from __future__ import annotations

import numpy as np

from cell_vision.visualization.sanity_check import compute_ece, gradcam_randomization_sanity_check


def test_gradcam_sanity_check_distinguishes_independent_vs_identical_maps() -> None:
    rng = np.random.default_rng(42)
    trained = [rng.random((7, 7)) for _ in range(10)]
    random_maps = [rng.random((7, 7)) for _ in range(10)]
    res_pass = gradcam_randomization_sanity_check(trained, random_maps)
    res_fail = gradcam_randomization_sanity_check(trained, trained)
    assert res_pass["passes_sanity_check"] is True
    assert res_fail["passes_sanity_check"] is False


def test_ece_zero_for_perfectly_calibrated_predictions() -> None:
    probs = np.array([[0.9, 0.1]] * 9 + [[0.9, 0.1]])
    labels = np.array([0] * 9 + [1])
    assert compute_ece(probs, labels) < 1e-6
