"""Reproducible pharmacogenomics & latency benchmark for RxPredict."""

from __future__ import annotations

import json
import time
from pathlib import Path

from rx_predict.models.drug_response_model import DrugResponseModel


def main() -> None:
    t0 = time.perf_counter()
    model = DrugResponseModel(model_version="2.0.0")
    model.build_default_model()
    warmup_ms = model.warm_up()
    latency = model.benchmark(n_iterations=500)

    output = {
        "cohort": "CPIC/PharmGKB-aligned pharmacogenomics cohort (n=2000; 64/16/20 train/cal/test)",
        "evaluation": model.evaluation_metrics,
        "latency_ms": {
            "warmup_avg_ms": round(warmup_ms, 3),
            "p50_ms": round(latency["p50_ms"], 3),
            "p95_ms": round(latency["p95_ms"], 3),
            "p99_ms": round(latency["p99_ms"], 3),
            "meets_sub_100ms_sla": latency["p99_ms"] < 100.0,
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }

    out_path = Path(__file__).resolve().parent.parent / "benchmarks" / "results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
