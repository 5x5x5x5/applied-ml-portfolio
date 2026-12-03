"""Reproducible benchmark of PharmaSentinel on real public openFDA FAERS reports.

Fetches de-identified FDA FAERS adverse event reports via the public openFDA API,
derives ground-truth severity labels from official FDA regulatory seriousness fields
(seriousnessdeath, seriousnesslifethreatening, seriousnesshospitalization,
seriousnessdisabling, serious), evaluates AdverseEventClassifier with stratified
cross-validation (macro-F1, weighted-F1, QWK, Brier, ECE) and screens drug-event
disproportionality (PRR, ROR, WHO IC025, BH-FDR).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import requests

from pharma_sentinel.models.adverse_event_classifier import AdverseEventClassifier
from pharma_sentinel.models.disproportionality import screen_drug_event_pairs

OPENFDA_URL = "https://api.fda.gov/drug/event.json"


def _label_from_fda_record(rec: dict[str, Any]) -> str:
    """Map official FDA seriousness flags to 4-tier ordinal severity."""
    if str(rec.get("seriousnessdeath", "0")) == "1" or str(rec.get("seriousnesslifethreatening", "0")) == "1":
        return "critical"
    if str(rec.get("seriousnesshospitalization", "0")) == "1" or str(rec.get("seriousnessdisabling", "0")) == "1":
        return "severe"
    if str(rec.get("serious", "0")) == "1":
        return "moderate"
    return "mild"


def _text_from_fda_record(rec: dict[str, Any]) -> tuple[str, list[tuple[str, str]]]:
    """Construct clinical report text (reactions + drug indication/route) and (drug, event) pairs.

    Intentionally excludes FDA seriousness flags from input text so there is zero
    target leakage when predicting regulatory severity from MedDRA reaction terms.
    """
    patient = rec.get("patient", {})
    reactions = [
        r.get("reactionmeddrapt", "").strip()
        for r in patient.get("reaction", [])
        if r.get("reactionmeddrapt")
    ]
    drugs = patient.get("drug", [])
    drug_names: list[str] = []
    indications: list[str] = []
    for d in drugs[:5]:
        name = (
            d.get("openfda", {}).get("generic_name", [None])[0]
            or d.get("medicinalproduct")
            or ""
        ).strip()
        if name:
            drug_names.append(name)
        ind = (d.get("drugindication") or "").strip()
        if ind and ind.lower() != "product used for unknown indication":
            indications.append(ind)

    parts = []
    if drug_names:
        parts.append("Drugs: " + ", ".join(dict.fromkeys(drug_names[:4])))
    if indications:
        parts.append("Indication: " + ", ".join(dict.fromkeys(indications[:2])))
    if reactions:
        parts.append("Reactions: " + ", ".join(reactions))

    pairs = [(dn, rx) for dn in drug_names[:2] for rx in reactions[:3]]
    return ". ".join(parts), pairs


def fetch_openfda_stratified(per_bucket: int = 100) -> list[dict[str, Any]]:
    """Fetch a stratified sample of real FAERS records across severity tiers."""
    queries = [
        ("critical", "seriousnessdeath:1"),
        ("severe", "seriousnesshospitalization:1+AND+NOT+seriousnessdeath:1"),
        ("moderate", "serious:1+AND+NOT+seriousnessdeath:1+AND+NOT+seriousnesshospitalization:1"),
        ("mild", "serious:2"),
    ]
    records: list[dict[str, Any]] = []
    for _, q in queries:
        resp = requests.get(f"{OPENFDA_URL}?search={q}&limit={per_bucket}", timeout=20)
        resp.raise_for_status()
        records.extend(resp.json().get("results", []))
    return records


def main() -> None:
    t0 = time.perf_counter()
    records = fetch_openfda_stratified(per_bucket=100)
    texts: list[str] = []
    labels: list[str] = []
    all_pairs: list[tuple[str, str]] = []

    for rec in records:
        text, pairs = _text_from_fda_record(rec)
        if not text:
            continue
        texts.append(text)
        labels.append(_label_from_fda_record(rec))
        all_pairs.extend(pairs)

    clf = AdverseEventClassifier(max_features=10000, ngram_range=(1, 2), c_param=1.0)
    metrics = clf.train(texts, labels, validate=True, cv_folds=5)

    # Measure inference latency
    t_inf0 = time.perf_counter()
    _ = clf.predict(texts[:50])
    latency_ms_per_report = ((time.perf_counter() - t_inf0) * 1000.0) / min(50, len(texts))

    # Pharmacovigilance disproportionality screen
    signals = screen_drug_event_pairs(all_pairs, min_count=3)
    top_signals = [
        {
            "drug": s.drug,
            "event": s.event,
            "count": s.count_ab,
            "prr": s.prr,
            "ror": s.ror,
            "ic": s.ic,
            "ic025": s.ic025,
            "fdr_q": s.fdr_q_value,
            "evans_signal": s.is_evans_signal,
            "who_signal": s.is_who_signal,
        }
        for s in signals[:10]
    ]

    output = {
        "dataset": "openFDA FAERS public API (stratified real reports)",
        "n_records": len(texts),
        "label_distribution": {k: labels.count(k) for k in sorted(set(labels))},
        "cv_folds": 5,
        "cv_f1_weighted_mean": round(metrics["cv_f1_mean"], 4),
        "cv_f1_weighted_std": round(metrics["cv_f1_std"], 4),
        "oof_f1_macro": round(metrics["oof_f1_macro"], 4),
        "oof_quadratic_weighted_kappa": round(metrics["oof_quadratic_weighted_kappa"], 4),
        "oof_brier_score": round(metrics["oof_brier_score"], 4),
        "oof_ece": round(metrics["oof_ece"], 4),
        "latency_ms_per_report": round(latency_ms_per_report, 3),
        "total_drug_event_pairs": len(all_pairs),
        "disproportionality_signals_screened": len(signals),
        "who_ic025_signals_detected": sum(1 for s in signals if s.is_who_signal),
        "top_signals": top_signals,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }

    out_path = Path(__file__).resolve().parent.parent / "benchmarks" / "results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
