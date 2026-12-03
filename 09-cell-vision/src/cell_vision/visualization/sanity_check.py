"""Adebayo et al. (2018) Model Parameter Randomization Sanity Check for Grad-CAM."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr


def compute_saliency_similarity(map_a: np.ndarray, map_b: np.ndarray) -> float:
    """Spearman rank correlation between two normalized 2D saliency maps."""
    a = np.asarray(map_a, dtype=np.float64).ravel()
    b = np.asarray(map_b, dtype=np.float64).ravel()
    if np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return 0.0
    corr = float(spearmanr(a, b).statistic)
    return 0.0 if np.isnan(corr) else corr


def gradcam_randomization_sanity_check(
    trained_maps: list[np.ndarray],
    randomized_maps: list[np.ndarray],
    max_allowed_abs_corr: float = 0.35,
) -> dict[str, float | bool]:
    """Verify Grad-CAM maps genuinely depend on learned model parameters (Adebayo et al., NeurIPS 2018)."""
    corrs = [compute_saliency_similarity(a, b) for a, b in zip(trained_maps, randomized_maps)]
    mean_corr = float(np.mean(corrs)) if corrs else 0.0
    return {
        "n_images": len(corrs),
        "mean_spearman_correlation": round(mean_corr, 4),
        "passes_sanity_check": abs(mean_corr) < max_allowed_abs_corr,
    }


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) over confidence bins."""
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accs = (preds == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (confs > lo) & (confs <= hi) if i > 0 else (confs >= lo) & (confs <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(accs[mask])) - float(np.mean(confs[mask])))
    return float(ece)
