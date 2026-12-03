"""Reproducible biostatistics benchmark for Clinical Trial EDA (Phase III RX-7281 vs Placebo)."""

from __future__ import annotations

import json
import time
from pathlib import Path

from clinical_eda.data_generator import BIOMARKER_COLS, generate_trial_dataset
from clinical_eda.stats import (
    biomarker_interaction_screen,
    response_rate_comparison,
    survival_analysis,
)


def main() -> None:
    t0 = time.perf_counter()
    df = generate_trial_dataset(n_patients=1200, seed=42)
    resp = response_rate_comparison(df)
    surv = survival_analysis(df)
    screen = biomarker_interaction_screen(df, BIOMARKER_COLS)

    output = {
        "trial": "Phase III RX-7281 vs Placebo (n=1,200; 1:1 randomized)",
        "primary_endpoint_response": resp,
        "secondary_endpoint_pfs_survival": surv,
        "predictive_biomarker_interaction_fdr": screen.to_dict(orient="records"),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }

    out_path = Path(__file__).resolve().parent.parent / "benchmarks" / "results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
