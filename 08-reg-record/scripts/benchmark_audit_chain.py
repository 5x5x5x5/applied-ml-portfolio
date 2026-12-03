"""Reproducible 21 CFR Part 11 cryptographic audit chain benchmark for RegRecord."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

from reg_record.services.audit_integrity import build_hash_chain, verify_hash_chain


def main() -> None:
    t0 = time.perf_counter()
    n = 5000
    events = [
        {
            "record_id": 1000 + (i % 250),
            "action": ["INSERT", "UPDATE", "REVIEW", "APPROVE"][i % 4],
            "actor": f"gxp_user_{i % 15:02d}",
            "timestamp_iso": f"2026-12-01T{(i // 3600) % 24:02d}:{(i // 60) % 60:02d}:{i % 60:02d}Z",
            "payload": {"status": "COMPLIANT", "version": i % 10},
        }
        for i in range(n)
    ]

    t_b0 = time.perf_counter()
    chain = build_hash_chain(events)
    build_ms = (time.perf_counter() - t_b0) * 1000.0

    t_v0 = time.perf_counter()
    clean_res = verify_hash_chain(chain)
    verify_ms = (time.perf_counter() - t_v0) * 1000.0

    # Adversarial tamper test suite (mutation, deletion, reordering)
    attacks = {
        "actor_spoof_mutation": [
            replace(e, actor="unauthorized") if idx == 2500 else e for idx, e in enumerate(chain)
        ],
        "middle_record_deletion": list(chain[:1000]) + list(chain[1001:]),
        "adjacent_record_swap": list(chain[:500]) + [chain[501], chain[500]] + list(chain[502:]),
    }
    attack_results = {name: not verify_hash_chain(attacked).valid for name, attacked in attacks.items()}

    output = {
        "n_audit_entries": n,
        "chain_build_ms": round(build_ms, 2),
        "full_chain_verify_ms": round(verify_ms, 2),
        "verify_throughput_entries_per_sec": round(n / max(verify_ms / 1000.0, 1e-6), 1),
        "clean_chain_valid": clean_res.valid,
        "tamper_attacks_detected": attack_results,
        "all_tamper_attacks_caught": all(attack_results.values()),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }

    out_path = Path(__file__).resolve().parent.parent / "benchmarks" / "results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
