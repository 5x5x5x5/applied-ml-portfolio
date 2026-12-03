"""Reproducible RDKit Descriptor Accuracy & PAINS Structural Alert Benchmark for PharmaAgents."""

from __future__ import annotations

import json
import time
from pathlib import Path

from pharma_agents.tools.molecule_tool import _parse_smiles_lightweight

# 8 FDA drugs with exact IUPAC molecular weights (Da) + 3 classic PAINS scaffolds
DRUG_PANEL = [
    ("aspirin", "CC(=O)Oc1ccccc1C(=O)O", 180.16, False),
    ("acetaminophen", "CC(=O)Nc1ccc(O)cc1", 151.16, False),
    ("ibuprofen", "CC(C)Cc1ccc(C(C)C(=O)O)cc1", 206.28, False),
    ("metformin", "CN(C)C(=N)NC(=N)N", 129.16, False),
    ("warfarin", "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O", 308.33, False),
    ("fluconazole", "OC(Cn1cncn1)(Cn1cncn1)c1ccc(F)cc1F", 306.27, False),
    ("imatinib", "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1", 493.60, False),
    ("atorvastatin", "CC(C)c1c(C(=O)Nc2ccccc2)c(-c2ccccc2)c(-c2ccc(F)cc2)n1CCC(O)CC(O)CC(=O)O", 558.64, False),
    ("pains_ene_rhodanine", "O=C1NC(=S)SC1=Cc1ccccc1", 221.30, True),
    ("pains_catechol", "Oc1ccccc1O", 110.11, True),
    ("pains_quinone", "O=C1C=CC(=O)C=C1", 108.09, True),
]


def main() -> None:
    t0 = time.perf_counter()
    mw_errs = []
    tp = fp = fn = tn = 0
    rows = []

    for name, smi, ref_mw, is_pains in DRUG_PANEL:
        res = _parse_smiles_lightweight(smi)
        err = abs(res["molecular_weight"] - ref_mw)
        mw_errs.append(err)
        pred_pains = len(res.get("pains_alerts", [])) > 0
        if is_pains and pred_pains:
            tp += 1
        elif not is_pains and pred_pains:
            fp += 1
        elif is_pains and not pred_pains:
            fn += 1
        else:
            tn += 1
        rows.append({
            "compound": name,
            "backend": res.get("backend", "fallback"),
            "mw_da": res["molecular_weight"],
            "ref_mw_da": ref_mw,
            "qed": res.get("qed"),
            "pains_alerts": res.get("pains_alerts", []),
        })

    output = {
        "n_compounds": len(DRUG_PANEL),
        "backend": rows[0]["backend"],
        "mean_abs_mw_error_da": round(sum(mw_errs) / len(mw_errs), 4),
        "pains_screening": {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "sensitivity": round(tp / max(tp + fn, 1), 4),
            "specificity": round(tn / max(tn + fp, 1), 4),
        },
        "compounds": rows,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }

    out_path = Path(__file__).resolve().parent.parent / "benchmarks" / "results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
