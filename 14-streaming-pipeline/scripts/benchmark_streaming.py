"""Reproducible throughput & pharmacovigilance signal detection benchmark for StreamRx."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path

from stream_rx.consumers.prescription_processor import PrescriptionProcessor
from stream_rx.consumers.signal_detector import SignalDetector


def main() -> None:
    t0 = time.perf_counter()
    # 1. Prescription interaction stream throughput (2,000 events across 500 patients -> 1,000 pairs)
    proc = PrescriptionProcessor()
    t_p0 = time.perf_counter()
    for i in range(2000):
        pat = f"PAT-{(i // 2) % 500:04d}"
        if i % 2 == 0:
            proc.check_interactions(pat, "anticoagulant", "Warfarin", "1234567890")
        else:
            proc.check_interactions(pat, "nsaid", "Ibuprofen", "1234567890")
    rx_elapsed = time.perf_counter() - t_p0
    alerts = proc.get_pending_alerts()

    # 2. Adverse event streaming signal detection with 100% drug-specific (c=0) signal
    det = SignalDetector()
    now_iso = datetime.now(UTC).isoformat()
    t_s0 = time.perf_counter()
    for i in range(25):
        det.process_event({
            "report_id": f"AE-SIG-{i:04d}",
            "event_type": "adverse_event",
            "timestamp": now_iso,
            "patient_id": f"PAT-SIG-{i:04d}",
            "patient_age": 64,
            "patient_sex": "M",
            "suspect_drugs": [{
                "drug_name": "Atorvastatin",
                "drug_ndc": "00002-4462-30",
                "drug_class": "statin",
                "role": "suspect",
                "dose": "40mg",
                "route": "oral",
            }],
            "concomitant_drugs": [],
            "reactions": [{
                "term": "Rhabdomyolysis",
                "meddra_pt_code": "10039020",
                "seriousness": "serious",
            }],
            "severity": "severe",
            "outcome": "recovering",
            "hospitalized": True,
            "reporter_type": "physician",
            "reporter_country": "US",
            "narrative": f"Atorvastatin rhabdomyolysis case {i}",
        })
    bg_drugs = ["Metformin", "Lisinopril", "Amlodipine", "Omeprazole", "Aspirin"]
    bg_rx = ["Headache", "Nausea", "Fatigue", "Dizziness", "Cough"]
    for i in range(475):
        det.process_event({
            "report_id": f"AE-BG-{i:04d}",
            "event_type": "adverse_event",
            "timestamp": now_iso,
            "patient_id": f"PAT-BG-{i:04d}",
            "patient_age": 52,
            "patient_sex": "F",
            "suspect_drugs": [{
                "drug_name": bg_drugs[i % 5],
                "drug_ndc": "00093-7180-01",
                "drug_class": "other",
                "role": "suspect",
                "dose": "500mg",
                "route": "oral",
            }],
            "concomitant_drugs": [],
            "reactions": [{
                "term": bg_rx[i % 5],
                "meddra_pt_code": "10019211",
                "seriousness": "non_serious",
            }],
            "severity": "mild",
            "outcome": "recovered",
            "hospitalized": False,
            "reporter_type": "physician",
            "reporter_country": "US",
            "narrative": f"Background case {i}",
        })
    signals = det.evaluate_signals()
    sig_elapsed = time.perf_counter() - t_s0

    ator_sig = [s for s in signals if s.drug_name == "Atorvastatin" and s.reaction_term == "Rhabdomyolysis"]
    cell = det._current_window.build_contingency("Atorvastatin", "Rhabdomyolysis")
    ic, ic025 = cell.information_component() or (0.0, 0.0)

    output = {
        "prescription_stream": {
            "n_events": 2000,
            "throughput_events_per_sec": round(2000 / max(rx_elapsed, 1e-6), 1),
            "ddi_alerts_emitted": len(alerts),
        },
        "adverse_event_signal_stream": {
            "n_events": 500,
            "dlq_count": det.stats["dlq_size"],
            "throughput_events_per_sec": round(500 / max(sig_elapsed, 1e-6), 1),
            "zero_cell_signal_detected": len(ator_sig) == 1,
            "atorvastatin_rhabdomyolysis_prr_corrected": round(cell.prr_corrected() or 0.0, 2),
            "atorvastatin_rhabdomyolysis_ic": round(ic, 4),
            "atorvastatin_rhabdomyolysis_ic025": round(ic025, 4),
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }

    out_path = Path(__file__).resolve().parent.parent / "benchmarks" / "results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
