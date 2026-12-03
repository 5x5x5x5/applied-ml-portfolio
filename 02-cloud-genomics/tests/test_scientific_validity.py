"""Tests for leakage-free CV, active-site missingness sentinel, and Tavtigian ACMG scoring."""

from __future__ import annotations

import numpy as np

from cloud_genomics.models.acmg_rules import evaluate_acmg_criteria
from cloud_genomics.models.variant_classifier import (
    VariantClass,
    VariantClassifier,
    VariantFeatures,
    generate_synthetic_training_data,
)


class TestScientificValidityGenomics:
    def test_unknown_active_site_distance_does_not_outscore_close_distance(self) -> None:
        clf = VariantClassifier(n_estimators=20)
        known_close = VariantFeatures(
            in_protein_domain=True, domain_conservation=0.9, distance_to_active_site=2.0
        )
        unknown_dist = VariantFeatures(
            in_protein_domain=True, domain_conservation=0.9, distance_to_active_site=-1.0
        )
        X = np.vstack([known_close.to_array(), unknown_dist.to_array()])
        eng = clf._engineer_features(X)
        # domain_impact is second-to-last column (before splice_impact)
        domain_impact_close = eng[0, -2]
        domain_impact_unknown = eng[1, -2]
        assert domain_impact_close > domain_impact_unknown

    def test_gene_grouped_cross_validation_and_oof_metrics(self) -> None:
        features, labels = generate_synthetic_training_data(n_samples=200, random_state=7)
        genes = [f"GENE_{i % 20}" for i in range(len(features))]
        clf = VariantClassifier(n_estimators=40, max_depth=8, random_state=7)
        metrics = clf.train(features, labels, calibrate=True, groups=genes)
        assert metrics.cv_strategy == "stratified_group_kfold"
        assert 0.0 <= metrics.oof_ece <= 1.0
        assert metrics.oof_brier_score >= 0.0
        assert metrics.oof_quadratic_weighted_kappa > 0.5
        assert metrics.oof_f1_macro > 0.5

    def test_acmg_tavtigian_ba1_benign(self) -> None:
        vf = VariantFeatures(gnomad_af=0.12, revel_score=0.1, cadd_phred=5.0)
        res = evaluate_acmg_criteria(vf)
        assert "BA1" in res.triggered_criteria
        assert res.classification == VariantClass.BENIGN
        assert res.posterior_probability < 0.001

    def test_acmg_tavtigian_pvs1_pm2_pp3_pathogenic(self) -> None:
        vf = VariantFeatures(
            gnomad_af=0.0,
            consequence="nonsense",
            in_protein_domain=True,
            domain_conservation=0.92,
            revel_score=0.91,
            cadd_phred=36.0,
        )
        res = evaluate_acmg_criteria(vf)
        assert "PVS1" in res.triggered_criteria
        assert "PM2_Supporting" in res.triggered_criteria
        assert res.classification == VariantClass.PATHOGENIC
        assert res.posterior_probability > 0.99
