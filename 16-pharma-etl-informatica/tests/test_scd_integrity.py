"""Tests for SCD Type-2 temporal invariants (no overlaps, no gaps, single active row)."""

from __future__ import annotations

from pharma_flow.framework.scd_integrity import verify_scd2_integrity


class TestSCD2Integrity:
    def test_valid_contiguous_history_passes(self) -> None:
        rows = [
            {"ndc": "123", "effective_from": "2026-01-01T00:00:00", "effective_to": "2026-06-01T00:00:00", "is_current": False},
            {"ndc": "123", "effective_from": "2026-06-01T00:00:00", "effective_to": None, "is_current": True},
        ]
        assert verify_scd2_integrity(rows, key_col="ndc") == []

    def test_detects_overlap_and_duplicate_current(self) -> None:
        rows = [
            {"ndc": "123", "effective_from": "2026-01-01T00:00:00", "effective_to": "2026-08-01T00:00:00", "is_current": True},
            {"ndc": "123", "effective_from": "2026-06-01T00:00:00", "effective_to": None, "is_current": True},
        ]
        rules = {v.rule for v in verify_scd2_integrity(rows, key_col="ndc")}
        assert "SINGLE_CURRENT" in rules
        assert "NO_OVERLAP" in rules

    def test_detects_temporal_gap(self) -> None:
        rows = [
            {"ndc": "456", "effective_from": "2026-01-01T00:00:00", "effective_to": "2026-03-01T00:00:00", "is_current": False},
            {"ndc": "456", "effective_from": "2026-04-01T00:00:00", "effective_to": None, "is_current": True},
        ]
        rules = {v.rule for v in verify_scd2_integrity(rows, key_col="ndc")}
        assert "NO_GAP" in rules
