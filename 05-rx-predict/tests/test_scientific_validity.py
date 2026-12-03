"""Tests verifying CPIC biological plausibility, calibration, and single/batch CI consistency."""

from __future__ import annotations

from typing import Any

from rx_predict.models.drug_response_model import RESPONSE_CLASSES, DrugResponseModel


class TestRxPredictScientificValidity:
    def test_cpic_poor_metabolizer_scores_worse_than_normal(
        self,
        trained_model: DrugResponseModel,
        sample_patient_data: dict[str, Any],
        poor_metabolizer_patient: dict[str, Any],
    ) -> None:
        normal_pred = trained_model.predict(sample_patient_data)
        poor_pred = trained_model.predict(poor_metabolizer_patient)
        normal_rank = RESPONSE_CLASSES.index(normal_pred.predicted_class)
        poor_rank = RESPONSE_CLASSES.index(poor_pred.predicted_class)
        assert poor_rank < normal_rank

    def test_single_and_batch_confidence_intervals_match(
        self,
        trained_model: DrugResponseModel,
        sample_patient_data: dict[str, Any],
    ) -> None:
        single = trained_model.predict(sample_patient_data)
        batch = trained_model.predict_batch([sample_patient_data]).predictions[0]
        assert single.predicted_class == batch.predicted_class
        assert single.confidence_lower == batch.confidence_lower
        assert single.confidence_upper == batch.confidence_upper

    def test_held_out_evaluation_and_calibration_metrics_recorded(
        self,
        trained_model: DrugResponseModel,
    ) -> None:
        m = trained_model.evaluation_metrics
        assert m["test_accuracy"] > 0.50
        assert m["test_quadratic_weighted_kappa"] > 0.55
        assert 0.0 <= m["calibrated_ece"] <= 0.15
        assert m["calibrated_ece"] <= m["uncalibrated_ece"] + 0.02
