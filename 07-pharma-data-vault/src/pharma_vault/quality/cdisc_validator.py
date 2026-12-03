"""CDISC SDTM / FDA identifier conformance and Data Vault 2.0 SHA-256 hash keys."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any

# FDA 10-digit (4-4-2, 5-3-2, 5-4-1) and 11-digit HIPAA (5-4-2) NDC formats
NDC_PATTERN = re.compile(r"^(?:\d{4}-\d{4}-\d{2}|\d{5}-\d{3}-\d{2}|\d{5}-\d{4}-\d{1}|\d{5}-\d{4}-\d{2})$")
NCT_PATTERN = re.compile(r"^NCT\d{8}$")
ISO_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")
CTCAE_GRADES = {1, 2, 3, 4, 5}


@dataclass(frozen=True)
class ConformanceIssue:
    field: str
    value: str
    rule: str
    message: str


def dv2_hash_key(*business_keys: Any) -> str:
    """Deterministic Data Vault 2.0 SHA-256 Hub/Link hash key (trimmed, uppercased, delimiter-safe)."""
    normalized = "||".join(str(k).strip().upper() if k is not None else "__NULL__" for k in business_keys)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def dv2_hash_diff(attributes: dict[str, Any]) -> str:
    """Deterministic Data Vault 2.0 SHA-256 Satellite hash-diff for idempotent SCD change detection."""
    parts = [
        f"{k}={'' if attributes[k] is None else str(attributes[k]).strip()}"
        for k in sorted(attributes.keys())
    ]
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def validate_ndc(ndc: str) -> bool:
    """Validate FDA 10-digit or 11-digit HIPAA NDC code format."""
    return bool(NDC_PATTERN.match((ndc or "").strip()))


def validate_nct_id(nct_id: str) -> bool:
    """Validate ClinicalTrials.gov NCT identifier format (NCT + 8 digits)."""
    return bool(NCT_PATTERN.match((nct_id or "").strip().upper()))


def validate_sdtm_ae_record(record: dict[str, Any]) -> list[ConformanceIssue]:
    """Validate an Adverse Event record against core CDISC SDTM AE / CTCAE v5 rules."""
    issues: list[ConformanceIssue] = []
    if record.get("ndc_code") and not validate_ndc(str(record["ndc_code"])):
        issues.append(ConformanceIssue("ndc_code", str(record["ndc_code"]), "FDA-NDC", "Invalid NDC format"))
    if record.get("nct_id") and not validate_nct_id(str(record["nct_id"])):
        issues.append(ConformanceIssue("nct_id", str(record["nct_id"]), "CTGOV-NCT", "Invalid NCT ID format"))

    grade = record.get("ctcae_grade")
    outcome = str(record.get("outcome", "")).strip().lower()
    if grade is not None:
        if grade not in CTCAE_GRADES:
            issues.append(ConformanceIssue("ctcae_grade", str(grade), "CTCAE-V5", "Grade must be 1..5"))
        elif grade == 5 and outcome not in ("fatal", "death"):
            issues.append(
                ConformanceIssue("outcome", outcome, "CTCAE-G5-FATAL", "CTCAE Grade 5 requires fatal outcome")
            )
        elif grade < 5 and outcome in ("fatal", "death"):
            issues.append(
                ConformanceIssue("ctcae_grade", str(grade), "CTCAE-FATAL-G5", "Fatal outcome requires Grade 5")
            )

    onset = str(record.get("onset_date", "")).strip()
    report_dt = str(record.get("report_date", "")).strip()
    if onset and report_dt and ISO_DATE_PATTERN.match(onset) and ISO_DATE_PATTERN.match(report_dt):
        if onset > report_dt:
            issues.append(
                ConformanceIssue("onset_date", onset, "SDTM-AE-CHRONO", "AE onset date cannot follow report date")
            )
    return issues
