"""Tests for 21 CFR Part 11 cryptographic hash-chained audit trail tamper detection."""

from __future__ import annotations

from dataclasses import replace

from reg_record.services.audit_integrity import build_hash_chain, verify_hash_chain


def _sample_events() -> list[dict]:
    return [
        {
            "record_id": 101,
            "action": "INSERT",
            "actor": "qa_analyst_1",
            "timestamp_iso": "2026-12-01T10:00:00Z",
            "payload": {"status": "PENDING", "requirement_type": "REMS"},
        },
        {
            "record_id": 101,
            "action": "UPDATE",
            "actor": "reg_director",
            "timestamp_iso": "2026-12-01T12:00:00Z",
            "payload": {"status": "SUBMITTED", "e_sig": "reg_director"},
        },
        {
            "record_id": 101,
            "action": "APPROVE",
            "actor": "vp_quality",
            "timestamp_iso": "2026-12-02T09:00:00Z",
            "payload": {"status": "APPROVED"},
        },
    ]


class TestAuditTrailIntegrity:
    def test_valid_chain_passes_verification(self) -> None:
        chain = build_hash_chain(_sample_events())
        res = verify_hash_chain(chain)
        assert res.valid is True
        assert res.entries_verified == 3
        assert res.first_broken_index is None

    def test_detects_retroactive_mutation(self) -> None:
        chain = build_hash_chain(_sample_events())
        tampered = list(chain)
        tampered[1] = replace(tampered[1], actor="spoofed_user")
        res = verify_hash_chain(tampered)
        assert res.valid is False
        assert res.first_broken_index == 1

    def test_detects_deleted_middle_record(self) -> None:
        chain = build_hash_chain(_sample_events())
        truncated = [chain[0], chain[2]]
        res = verify_hash_chain(truncated)
        assert res.valid is False
        assert res.first_broken_index == 1
