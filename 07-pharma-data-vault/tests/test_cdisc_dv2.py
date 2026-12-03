"""Tests for CDISC SDTM conformance and Data Vault 2.0 hash key/diff determinism."""

from __future__ import annotations

from pharma_vault.quality.cdisc_validator import (
    dv2_hash_diff,
    dv2_hash_key,
    validate_nct_id,
    validate_ndc,
    validate_sdtm_ae_record,
)


class TestDataVaultScientificValidity:
    def test_dv2_hash_key_normalized_and_deterministic(self) -> None:
        assert dv2_hash_key("  ndc-123 ", "site_a") == dv2_hash_key("NDC-123", "SITE_A")
        assert len(dv2_hash_key("A", "B")) == 64

    def test_dv2_hash_diff_order_independent_and_change_sensitive(self) -> None:
        d1 = {"drug_name": "Warfarin", "strength": "5mg"}
        d2 = {"strength": "5mg", "drug_name": "Warfarin"}
        d3 = {"drug_name": "Warfarin", "strength": "10mg"}
        assert dv2_hash_diff(d1) == dv2_hash_diff(d2)
        assert dv2_hash_diff(d1) != dv2_hash_diff(d3)

    def test_ndc_and_nct_validation(self) -> None:
        assert validate_ndc("12345-6789-01")
        assert validate_ndc("0069-3150-83")
        assert not validate_ndc("BAD-NDC")
        assert validate_nct_id("NCT04567890")
        assert not validate_nct_id("NCT123")

    def test_sdtm_ctcae_consistency_and_chronology(self) -> None:
        bad = {
            "ndc_code": "12345-6789-01",
            "nct_id": "NCT01234567",
            "ctcae_grade": 5,
            "outcome": "recovered",
            "onset_date": "2026-05-10",
            "report_date": "2026-05-01",
        }
        issues = validate_sdtm_ae_record(bad)
        rules = {i.rule for i in issues}
        assert "CTCAE-G5-FATAL" in rules
        assert "SDTM-AE-CHRONO" in rules
