"""Tests for survival analysis, predictive interaction testing with BH-FDR, and OR orientation."""

from __future__ import annotations

from clinical_eda.data_generator import BIOMARKER_COLS, generate_trial_dataset
from clinical_eda.stats import (
    biomarker_interaction_screen,
    response_rate_comparison,
    survival_analysis,
)


class TestClinicalBiostatistics:
    def test_odds_ratio_properly_oriented_active_over_placebo(self) -> None:
        df = generate_trial_dataset(n_patients=1200, seed=42)
        res = response_rate_comparison(df)
        assert res["treatment_arm"] == "RX-7281"
        assert res["control_arm"] == "Placebo"
        # RX-7281 is efficacious -> rate_difference > 0 and OR > 1
        assert res["rate_difference"] > 0.3
        assert res["odds_ratio"] > 3.0
        assert res["odds_ratio_95ci"][0] > 2.0

    def test_survival_kaplan_meier_logrank_and_cox_hr(self) -> None:
        df = generate_trial_dataset(n_patients=1200, seed=42)
        surv = survival_analysis(df)
        assert surv["cox_hazard_ratio"] < 0.75  # RX-7281 reduces hazard of progression
        assert surv["cox_hr_95ci"][1] < 1.0
        assert surv["logrank_p_value"] < 0.001
        assert surv["km_median_pfs_weeks"]["RX-7281"] > surv["km_median_pfs_weeks"]["Placebo"]

    def test_predictive_interaction_screen_recovers_true_inflammatory_panel(self) -> None:
        df = generate_trial_dataset(n_patients=1200, seed=42)
        screen = biomarker_interaction_screen(df, BIOMARKER_COLS + ["inflammation_index"])
        detected = set(screen.loc[screen["predictive_fdr_0.05"], "biomarker"].tolist())
        # True predictive inflammatory signature recovered with zero false discoveries
        assert {"inflammation_index", "il6_baseline", "tnf_baseline"}.issubset(detected)
        assert "albumin_baseline" not in detected
        assert "hemoglobin_baseline" not in detected
        assert "wbc_baseline" not in detected
