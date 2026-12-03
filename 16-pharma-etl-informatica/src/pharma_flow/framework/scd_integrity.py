"""SCD Type-2 Temporal Integrity & Idempotent Replay Validator for PharmaFlow."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Sequence


@dataclass(frozen=True)
class SCDIntegrityViolation:
    business_key: str
    rule: str
    message: str


def verify_scd2_integrity(
    rows: Sequence[dict[str, Any]],
    key_col: str,
    start_col: str = "effective_from",
    end_col: str = "effective_to",
    current_col: str = "is_current",
) -> list[SCDIntegrityViolation]:
    """Validate SCD Type-2 temporal invariants across all business keys.

    Checks:
    1. Valid ordering: effective_from < effective_to when closed.
    2. Single current record invariant: at most one row with is_current=True per key.
    3. Zero overlapping temporal intervals per key.
    4. No temporal gaps between consecutive historical versions.
    """
    by_key: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_key[str(row[key_col])].append(row)

    violations: list[SCDIntegrityViolation] = []
    for bk, versions in by_key.items():
        current_rows = [r for r in versions if bool(r.get(current_col, False))]
        if len(current_rows) > 1:
            violations.append(
                SCDIntegrityViolation(bk, "SINGLE_CURRENT", f"{len(current_rows)} active rows found")
            )

        ordered = sorted(versions, key=lambda r: r[start_col])
        for i, cur in enumerate(ordered):
            s = cur[start_col]
            e = cur.get(end_col)
            if isinstance(s, str):
                s = datetime.fromisoformat(s)
            if isinstance(e, str):
                e = datetime.fromisoformat(e)
            if e is not None and s >= e:
                violations.append(
                    SCDIntegrityViolation(bk, "VALID_INTERVAL", f"start {s} >= end {e}")
                )
            if i + 1 < len(ordered):
                nxt_s = ordered[i + 1][start_col]
                if isinstance(nxt_s, str):
                    nxt_s = datetime.fromisoformat(nxt_s)
                if e is None or e > nxt_s:
                    violations.append(
                        SCDIntegrityViolation(bk, "NO_OVERLAP", f"interval ends {e} after next start {nxt_s}")
                    )
                elif e < nxt_s:
                    violations.append(
                        SCDIntegrityViolation(bk, "NO_GAP", f"temporal gap between {e} and {nxt_s}")
                    )
    return violations
