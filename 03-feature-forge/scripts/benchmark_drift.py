"""Monte Carlo statistical power and FPR calibration benchmark for FeatureForge drift detectors."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from feature_forge.drift.feature_drift_detector import FeatureDriftDetector


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(42)
    n_trials = 200
    n_samples = 500

    regimes = {
        "null_no_shift": lambda r: r.normal(0.0, 1.0, size=n_samples),
        "mean_shift_0.25sd": lambda r: r.normal(0.25, 1.0, size=n_samples),
        "mean_shift_0.50sd": lambda r: r.normal(0.50, 1.0, size=n_samples),
        "mean_shift_1.00sd": lambda r: r.normal(1.00, 1.0, size=n_samples),
        "variance_shift_1.5x": lambda r: r.normal(0.0, 1.5, size=n_samples),
        "tail_contamination_10pct": lambda r: np.concatenate(
            [r.normal(0.0, 1.0, size=int(0.9 * n_samples)), r.normal(5.0, 1.0, size=int(0.1 * n_samples))]
        ),
    }

    summary = {}
    for name, sampler in regimes.items():
        psi_hits = 0
        ks_hits = 0
        wass_vals = []
        energy_vals = []
        psi_vals = []
        for _ in range(n_trials):
            base = rng.normal(0.0, 1.0, size=n_samples)
            curr = sampler(rng)
            psi = FeatureDriftDetector.compute_psi_from_samples(base, curr, n_bins=10)
            _, ks_p = FeatureDriftDetector.ks_test(base, curr)
            wass = FeatureDriftDetector.wasserstein_drift(base, curr, normalize=True)
            energy = FeatureDriftDetector.energy_distance_drift(base, curr)
            psi_vals.append(psi)
            wass_vals.append(wass)
            energy_vals.append(energy)
            if psi >= 0.1:
                psi_hits += 1
            if ks_p < 0.05:
                ks_hits += 1
        summary[name] = {
            "psi_detection_rate_at_0.1": round(psi_hits / n_trials, 4),
            "ks_detection_rate_at_0.05": round(ks_hits / n_trials, 4),
            "mean_psi": round(float(np.mean(psi_vals)), 4),
            "mean_normalized_wasserstein": round(float(np.mean(wass_vals)), 4),
            "mean_energy_distance": round(float(np.mean(energy_vals)), 4),
        }

    # Verify BH-FDR false-discovery rate across 20 simultaneous null features
    fdr_any_fp = 0
    uncorrected_any_fp = 0
    for _ in range(n_trials):
        pvals = [
            FeatureDriftDetector.ks_test(rng.normal(0, 1, n_samples), rng.normal(0, 1, n_samples))[1]
            for _ in range(20)
        ]
        qvals = FeatureDriftDetector.apply_benjamini_hochberg(pvals)
        if any(p < 0.05 for p in pvals):
            uncorrected_any_fp += 1
        if any(q < 0.05 for q in qvals):
            fdr_any_fp += 1

    output = {
        "n_trials_per_regime": n_trials,
        "n_samples_per_window": n_samples,
        "regimes": summary,
        "multi_feature_20_null_fwer": {
            "uncorrected_ks_0.05": round(uncorrected_any_fp / n_trials, 4),
            "bh_fdr_0.05": round(fdr_any_fp / n_trials, 4),
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }

    out_path = Path(__file__).resolve().parent.parent / "benchmarks" / "results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
