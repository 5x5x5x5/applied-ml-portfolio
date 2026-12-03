"""Tests for clinical negation NLP, calibration metrics, and pharmacovigilance disproportionality."""

from __future__ import annotations

import pytest

from pharma_sentinel.models.adverse_event_classifier import (
    AdverseEventClassifier,
    TextPreprocessor,
)
from pharma_sentinel.models.disproportionality import (
    compute_disproportionality,
    screen_drug_event_pairs,
)


class TestNegationAwarePreprocessing:
    """Verify clinical negation scope and phrase precedence."""

    def test_negated_critical_keyword_not_flagged_positive(self) -> None:
        prep = TextPreprocessor()
        out = prep.transform(["Patient denies cardiac arrest and no evidence of stroke"])[0]
        assert "NEG_SEV_CRITICAL" in out
        assert " SEV_CRITICAL" not in f" {out}"

    def test_non_fatal_hyphenated_negation(self) -> None:
        prep = TextPreprocessor()
        out = prep.transform(["Non-fatal mild headache reported"])[0]
        assert "NEG_SEV_CRITICAL" in out
        assert " SEV_CRITICAL" not in f" {out}"
        assert "SEV_MILD" in out

    def test_contrast_terminator_ends_negation(self) -> None:
        prep = TextPreprocessor()
        out = prep.transform(["No nausea, however patient developed anaphylaxis"])[0]
        assert "NEG_SEV_MILD" in out
        assert "SEV_CRITICAL" in out

    def test_longest_phrase_precedence_mild_rash(self) -> None:
        prep = TextPreprocessor()
        out = prep.transform(["Patient developed mild rash on forearm"])[0]
        assert "SEV_MILD" in out
        assert "SEV_MODERATE" not in out


class TestDisproportionalitySignals:
    """Verify PRR, ROR, WHO IC025, and Benjamini-Hochberg FDR screening."""

    def test_known_strong_signal(self) -> None:
        # Drug A has 30/100 events vs 10/900 background -> PRR = 27.0
        sig = compute_disproportionality("drug_a", "rhabdomyolysis", a=30, b=70, c=10, d=890)
        assert sig.prr == pytest.approx(27.0, rel=1e-3)
        assert sig.prr_ci_lower > 10.0
        assert sig.ror > 30.0
        assert sig.ic > 2.0
        assert sig.ic025 > 1.0
        assert sig.is_evans_signal is True
        assert sig.is_who_signal is True

    def test_null_signal_not_flagged(self) -> None:
        # Equal rates: 10/100 vs 90/900 -> PRR = 1.0
        sig = compute_disproportionality("drug_b", "headache", a=10, b=90, c=90, d=810)
        assert sig.prr == pytest.approx(1.0, rel=1e-3)
        assert sig.is_evans_signal is False
        assert sig.is_who_signal is False

    def test_zero_cell_continuity_correction(self) -> None:
        sig = compute_disproportionality("drug_c", "rare_event", a=5, b=95, c=0, d=900)
        assert sig.prr > 1.0
        assert sig.ror > 1.0
        assert sig.ic025 > 0.0

    def test_screen_with_fdr_control(self) -> None:
        reports = (
            [("statin", "rhabdomyolysis")] * 15
            + [("statin", "headache")] * 5
            + [("aspirin", "headache")] * 40
            + [("aspirin", "nausea")] * 40
            + [("metformin", "nausea")] * 40
            + [("metformin", "headache")] * 40
        )
        signals = screen_drug_event_pairs(reports, min_count=3)
        assert len(signals) >= 4
        top = signals[0]
        assert top.drug == "statin"
        assert top.event == "rhabdomyolysis"
        assert top.is_who_signal is True
        assert top.fdr_q_value is not None
        assert top.fdr_q_value < 0.01


class TestCalibrationAndOrdinalMetrics:
    """Verify OOF ordinal kappa, Brier score, and ECE are computed."""

    def test_train_reports_oof_qwk_brier_ece(
        self, sample_training_texts: list[str], sample_training_labels: list[str]
    ) -> None:
        clf = AdverseEventClassifier(max_features=5000, ngram_range=(1, 2))
        metrics = clf.train(sample_training_texts, sample_training_labels, validate=True, cv_folds=2)
        assert "oof_quadratic_weighted_kappa" in metrics
        assert "oof_brier_score" in metrics
        assert "oof_ece" in metrics
        assert 0.0 <= metrics["oof_ece"] <= 1.0
        assert metrics["oof_brier_score"] >= 0.0
