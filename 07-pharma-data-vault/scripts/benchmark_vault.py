"""Reproducible Data Vault 2.0 & CDISC SDTM conformance benchmark for PharmaDataVault."""

from __future__ import annotations

import json
import time
from pathlib import Path

from pharma_vault.quality.cdisc_validator import (
    dv2_hash_diff,
    dv2_hash_key,
    validate_sdtm_ae_record,
)


def main() -> None:
    t0 = time.perf_counter()
    n = 5000
    t_hash0 = time.perf_counter()
    keys = [dv2_hash_key(f"12345-{i:04d}-01", f"SITE-{i % 25:02d}") for i in range(n)]
    diffs = [
        dv2_hash_diff({"drug_name": f"Drug-{i % 50}", "strength": "500mg", "status": "ACTIVE"})
        for i in range(n)
    ]
    hash_elapsed = time.perf_counter() - t_hash0

    # Verify determinism & uniqueness
    keys_repeat = [dv2_hash_key(f" 12345-{i:04d}-01 ", f"site-{i % 25:02d}") for i in range(n)]
    deterministic_100pct = keys == keys_repeat

    # CDISC SDTM / CTCAE validation accuracy across clean + injected defect records
    defects_injected = 0
    defects_caught = 0
    false_positives = 0
    for i in range(1000):
        is_bad = i % 4 == 0
        rec = {
            "ndc_code": "BAD-NDC" if (is_bad and i % 16 == 0) else f"12345-{i % 9000 + 1000:04d}-01",
            "nct_id": "NCT123" if (is_bad and i % 16 == 4) else f"NCT{10000000 + i}",
            "ctcae_grade": 5 if (is_bad and i % 16 == 8) else 2,
            "outcome": "recovered",
            "onset_date": "2026-06-15" if (is_bad and i % 16 == 12) else "2026-05-01",
            "report_date": "2026-05-10",
        }
        issues = validate_sdtm_ae_record(rec)
        if is_bad:
            defects_injected += 1
            if issues:
                defects_caught += 1
        elif issues:
            false_positives += 1

    output = {
        "n_records_hashed": n,
        "dv2_hash_throughput_records_per_sec": round(n / max(hash_elapsed, 1e-6), 1),
        "dv2_hash_unique_keys": len(set(keys)),
        "dv2_hash_deterministic_normalized": deterministic_100pct,
        "cdisc_sdtm_validation": {
            "n_records_checked": 1000,
            "defects_injected": defects_injected,
            "defects_caught": defects_caught,
            "recall": round(defects_caught / max(defects_injected, 1), 4),
            "false_positives": false_positives,
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }

    out_path = Path(__file__).resolve().parent.parent / "benchmarks" / "results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
