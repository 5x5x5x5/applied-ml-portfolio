"""Reproducible SCD Type-2 temporal integrity benchmark for PharmaFlow."""

from __future__ import annotations

import json
import time
from pathlib import Path

from pharma_flow.framework.scd_integrity import verify_scd2_integrity


def main() -> None:
    t0 = time.perf_counter()
    # 5,000 contiguous SCD2 drug master rows across 1,000 NDC keys (5 historical versions each)
    clean_rows = []
    for k in range(1000):
        for v in range(5):
            clean_rows.append({
                "ndc": f"12345-{k:04d}-01",
                "effective_from": f"202{1 + v}-01-01T00:00:00",
                "effective_to": None if v == 4 else f"202{2 + v}-01-01T00:00:00",
                "is_current": v == 4,
            })

    t_v0 = time.perf_counter()
    clean_violations = verify_scd2_integrity(clean_rows, key_col="ndc")
    verify_ms = (time.perf_counter() - t_v0) * 1000.0

    # Inject 30 known SCD2 anomalies (10 overlaps, 10 gaps, 10 duplicate active rows)
    corrupted = [dict(r) for r in clean_rows]
    for idx in range(0, 10):
        corrupted[idx * 5]["effective_to"] = "2022-06-01T00:00:00"  # overlap
    for idx in range(10, 20):
        corrupted[idx * 5]["effective_to"] = "2021-09-01T00:00:00"  # gap
    for idx in range(20, 30):
        corrupted[idx * 5]["is_current"] = True  # duplicate active

    found = verify_scd2_integrity(corrupted, key_col="ndc")
    by_rule: dict[str, int] = {}
    for v in found:
        by_rule[v.rule] = by_rule.get(v.rule, 0) + 1

    output = {
        "n_scd2_rows": len(clean_rows),
        "n_business_keys": 1000,
        "clean_violations": len(clean_violations),
        "verify_ms": round(verify_ms, 2),
        "throughput_rows_per_sec": round(len(clean_rows) / max(verify_ms / 1000.0, 1e-6), 1),
        "injected_30_anomalies_detected_by_rule": by_rule,
        "all_30_anomalies_caught": len(found) == 30,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }

    out_path = Path(__file__).resolve().parent.parent / "benchmarks" / "results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
