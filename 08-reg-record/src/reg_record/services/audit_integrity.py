"""21 CFR Part 11 Cryptographic Hash-Chained Audit Trail Verification.

Provides tamper-evident SHA-256 hash chaining over regulatory audit records so any
post-hoc alteration, deletion, insertion, or reordering is cryptographically detected.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Sequence

GENESIS_HASH = "0" * 64


@dataclass(frozen=True)
class ChainedAuditEntry:
    sequence_no: int
    record_id: int
    action: str
    actor: str
    timestamp_iso: str
    payload_hash: str
    prev_hash: str
    entry_hash: str


@dataclass(frozen=True)
class ChainVerificationResult:
    valid: bool
    entries_verified: int
    first_broken_index: int | None
    reason: str | None


def compute_payload_hash(payload: dict[str, Any] | None) -> str:
    """Canonical SHA-256 digest of a JSON-serializable audit payload."""
    canonical = json.dumps(payload or {}, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_hash_chain(records: Sequence[dict[str, Any]]) -> list[ChainedAuditEntry]:
    """Construct a tamper-evident 21 CFR Part 11 SHA-256 hash chain from ordered audit events."""
    chain: list[ChainedAuditEntry] = []
    prev_hash = GENESIS_HASH
    for idx, rec in enumerate(records, start=1):
        p_hash = compute_payload_hash(rec.get("payload"))
        material = f"{idx}|{rec['record_id']}|{rec['action']}|{rec['actor']}|{rec['timestamp_iso']}|{p_hash}|{prev_hash}"
        entry_hash = hashlib.sha256(material.encode("utf-8")).hexdigest()
        chain.append(
            ChainedAuditEntry(
                sequence_no=idx,
                record_id=int(rec["record_id"]),
                action=str(rec["action"]),
                actor=str(rec["actor"]),
                timestamp_iso=str(rec["timestamp_iso"]),
                payload_hash=p_hash,
                prev_hash=prev_hash,
                entry_hash=entry_hash,
            )
        )
        prev_hash = entry_hash
    return chain


def verify_hash_chain(chain: Sequence[ChainedAuditEntry]) -> ChainVerificationResult:
    """Verify full cryptographic integrity and sequence continuity of a hash-chained audit trail."""
    expected_prev = GENESIS_HASH
    for idx, entry in enumerate(chain):
        expected_seq = idx + 1
        if entry.sequence_no != expected_seq:
            return ChainVerificationResult(
                valid=False,
                entries_verified=idx,
                first_broken_index=idx,
                reason=f"Sequence gap/reorder at index {idx}: expected {expected_seq}, got {entry.sequence_no}",
            )
        if entry.prev_hash != expected_prev:
            return ChainVerificationResult(
                valid=False,
                entries_verified=idx,
                first_broken_index=idx,
                reason=f"Broken prev_hash link at sequence {entry.sequence_no}",
            )
        material = (
            f"{entry.sequence_no}|{entry.record_id}|{entry.action}|{entry.actor}|"
            f"{entry.timestamp_iso}|{entry.payload_hash}|{entry.prev_hash}"
        )
        recomputed = hashlib.sha256(material.encode("utf-8")).hexdigest()
        if entry.entry_hash != recomputed:
            return ChainVerificationResult(
                valid=False,
                entries_verified=idx,
                first_broken_index=idx,
                reason=f"Tampered entry_hash at sequence {entry.sequence_no}",
            )
        expected_prev = entry.entry_hash

    return ChainVerificationResult(
        valid=True,
        entries_verified=len(chain),
        first_broken_index=None,
        reason=None,
    )
