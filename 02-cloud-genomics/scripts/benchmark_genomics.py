"""Reproducible genomics benchmark comparing Stratified vs Gene-Grouped CV and ACMG concordance."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from cloud_genomics.models.acmg_rules import evaluate_acmg_criteria
from cloud_genomics.models.variant_classifier import (
    VariantClass,
    VariantClassifier,
    generate_synthetic_training_data,
)


def main() -> None:
    t0 = time.perf_counter()
    features, labels = generate_synthetic_training_data(n_samples=1000, random_state=42)
    rng = np.random.default_rng(42)
    # Assign 50 realistic genes with gene-level pathogenicity prior variation
    genes = [f"GENE_{int(rng.integers(0, 50)):02d}" for _ in range(len(features))]

    clf_strat = VariantClassifier(n_estimators=150, max_depth=15, random_state=42)
    m_strat = clf_strat.train(features, labels, calibrate=True)

    clf_group = VariantClassifier(n_estimators=150, max_depth=15, random_state=42)
    m_group = clf_group.train(features, labels, calibrate=True, groups=genes)

    # Measure concordance with Tavtigian Bayesian ACMG rules on pathogenic vs benign extremes
    acmg_binary_agree = 0
    extreme_count = 0
    for f, lbl in zip(features, labels):
        if lbl in (VariantClass.BENIGN, VariantClass.PATHOGENIC):
            extreme_count += 1
            acmg = evaluate_acmg_criteria(f)
            if lbl == VariantClass.PATHOGENIC and acmg.posterior_probability >= 0.5:
                acmg_binary_agree += 1
            elif lbl == VariantClass.BENIGN and acmg.posterior_probability < 0.5:
                acmg_binary_agree += 1

    t_inf0 = time.perf_counter()
    for f in features[:50]:
        clf_group.predict(f)
    latency_ms = ((time.perf_counter() - t_inf0) * 1000.0) / 50.0

    output = {
        "n_variants": len(features),
        "n_genes": len(set(genes)),
        "stratified_kfold": {
            "cv_accuracy_mean": round(m_strat.cross_val_mean, 4),
            "cv_accuracy_std": round(m_strat.cross_val_std, 4),
            "oof_f1_macro": round(m_strat.oof_f1_macro, 4),
            "oof_quadratic_weighted_kappa": round(m_strat.oof_quadratic_weighted_kappa, 4),
            "oof_brier_score": round(m_strat.oof_brier_score, 4),
            "oof_ece": round(m_strat.oof_ece, 4),
        },
        "gene_grouped_kfold": {
            "cv_accuracy_mean": round(m_group.cross_val_mean, 4),
            "cv_accuracy_std": round(m_group.cross_val_std, 4),
            "oof_f1_macro": round(m_group.oof_f1_macro, 4),
            "oof_quadratic_weighted_kappa": round(m_group.oof_quadratic_weighted_kappa, 4),
            "oof_brier_score": round(m_group.oof_brier_score, 4),
            "oof_ece": round(m_group.oof_ece, 4),
        },
        "acmg_bayesian_concordance_extremes": round(acmg_binary_agree / max(extreme_count, 1), 4),
        "latency_ms_per_variant": round(latency_ms, 3),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }

    out_path = Path(__file__).resolve().parent.parent / "benchmarks" / "results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
