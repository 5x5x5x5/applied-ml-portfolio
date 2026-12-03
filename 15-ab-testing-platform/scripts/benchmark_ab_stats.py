"""Monte Carlo verification of peeking inflation vs mSPRT, CUPED variance reduction, and SRM."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from model_lab.analysis.statistical_engine import StatisticalEngine


def main() -> None:
    t0 = time.perf_counter()
    engine = StatisticalEngine(default_alpha=0.05)
    rng = np.random.default_rng(42)

    # 1. Peeking Type-I error inflation (10 sequential looks at n=50..500) under H0
    n_sims = 600
    look_points = list(range(50, 501, 50))
    naive_fp = 0
    msprt_fp = 0
    for _ in range(n_sims):
        c = rng.normal(0.0, 1.0, size=500)
        t = rng.normal(0.0, 1.0, size=500)
        naive_hit = False
        msprt_hit = False
        for n in look_points:
            if engine.two_sample_ttest(c[:n], t[:n], alpha=0.05).is_significant:
                naive_hit = True
            if engine.msprt_test(c[:n], t[:n], tau_sq=0.05, alpha=0.05)["is_significant"]:
                msprt_hit = True
        naive_fp += int(naive_hit)
        msprt_fp += int(msprt_hit)

    # 2. CUPED variance reduction & power boost (rho = 0.70, true lift = 0.12 SD, n = 400/arm)
    raw_hits = 0
    cuped_hits = 0
    var_reds = []
    for _ in range(300):
        xc = rng.normal(0.0, 1.0, size=400)
        xt = rng.normal(0.0, 1.0, size=400)
        yc = 0.70 * xc + np.sqrt(1 - 0.70**2) * rng.normal(0.0, 1.0, size=400)
        yt = 0.12 + 0.70 * xt + np.sqrt(1 - 0.70**2) * rng.normal(0.0, 1.0, size=400)
        res = engine.cuped_ttest(yc, yt, xc, xt, alpha=0.05)
        raw_hits += int(res["raw_result"].is_significant)
        cuped_hits += int(res["cuped_result"].is_significant)
        var_reds.append(res["variance_reduction_pct"])

    # 3. SRM check
    srm_clean = engine.check_sample_ratio_mismatch([5012, 4988], [0.5, 0.5])
    srm_skew = engine.check_sample_ratio_mismatch([5250, 4750], [0.5, 0.5])

    output = {
        "sequential_peeking_10_looks_null_fpr": {
            "n_simulations": n_sims,
            "nominal_alpha": 0.05,
            "naive_ttest_peeking_fpr": round(naive_fp / n_sims, 4),
            "msprt_always_valid_fpr": round(msprt_fp / n_sims, 4),
        },
        "cuped_variance_reduction_rho_0.70": {
            "n_simulations": 300,
            "mean_variance_reduction_pct": round(float(np.mean(var_reds)), 2),
            "theoretical_r_squared_pct": 49.0,
            "raw_ttest_power": round(raw_hits / 300, 4),
            "cuped_ttest_power": round(cuped_hits / 300, 4),
        },
        "sample_ratio_mismatch": {
            "balanced_5012_4988_detected": srm_clean["srm_detected"],
            "skewed_5250_4750_detected": srm_skew["srm_detected"],
            "skewed_p_value": round(srm_skew["p_value"], 8),
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }

    out_path = Path(__file__).resolve().parent.parent / "benchmarks" / "results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
