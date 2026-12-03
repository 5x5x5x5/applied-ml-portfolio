"""Tests for held-out temperature scaling calibration and OOD rejection."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from plant_pathologist.models.calibration import evaluate_ood_rejection, fit_temperature_scaling


def test_temperature_scaling_reduces_overconfident_nll() -> None:
    torch.manual_seed(42)
    # Overconfident logits (scaled by 4x) with 15% label noise
    labels = torch.randint(0, 3, (300,))
    logits = torch.randn(300, 3) * 0.5
    logits[torch.arange(300), labels] += 1.5
    flip = torch.rand(300) < 0.15
    labels[flip] = (labels[flip] + 1) % 3
    overconf_logits = logits * 4.0

    nll_before = float(F.cross_entropy(overconf_logits, labels).item())
    temp = fit_temperature_scaling(overconf_logits, labels)
    nll_after = float(F.cross_entropy(overconf_logits / temp, labels).item())
    assert temp > 1.5
    assert nll_after < nll_before


def test_ood_rejection_separates_peaked_id_from_flat_ood() -> None:
    rng = np.random.default_rng(7)
    id_logits = rng.normal(0, 0.5, size=(100, 3))
    id_logits[:, 0] += 5.0
    ood_logits = rng.normal(0, 0.3, size=(100, 3))
    res = evaluate_ood_rejection(id_logits, ood_logits)
    assert res["msp_ood_auroc"] > 0.95
    assert res["energy_ood_auroc"] > 0.95
