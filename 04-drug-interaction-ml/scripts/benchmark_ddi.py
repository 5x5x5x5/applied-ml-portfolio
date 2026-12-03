"""Reproducible DDI benchmark on 30 real FDA-approved clinical drugs (canonical SMILES).

Evaluates symmetric RDKit molecular features + XGBoost across three splitting regimes
to quantify drug-entity leakage:
1. Random Pair Split (optimistic baseline — leaks drug identities)
2. Cold-Drug Split (S1/S2 — unseen drugs in test pairs)
3. Bemis-Murcko Scaffold Split (zero scaffold overlap between train and held-out drugs)
"""

from __future__ import annotations

import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from drug_interaction.features.molecular_features import MolecularFeatureExtractor
from drug_interaction.models.interaction_predictor import (
    DrugInteractionPredictor,
    HyperparameterConfig,
)
from drug_interaction.models.splits import cold_drug_pair_split, scaffold_pair_split

# 30 real FDA-approved drugs with verified SMILES and pharmacological class tags
FDA_DRUGS: list[tuple[str, str, set[str]]] = [
    ("warfarin", "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O", {"anticoagulant", "cyp2c9_sub"}),
    ("apixaban", "COc1ccc(-n2nc(C(N)=O)c3c2C(=O)N(c2ccc(N4CCCCC4=O)cc2)CC3)cc1", {"anticoagulant", "cyp3a4_sub"}),
    ("clopidogrel", "COC(=O)C(c1ccccc1Cl)N1CCc2sccc2C1", {"antiplatelet", "cyp2c19_sub"}),
    ("aspirin", "CC(=O)Oc1ccccc1C(=O)O", {"nsaid", "antiplatelet"}),
    ("ibuprofen", "CC(C)Cc1ccc(C(C)C(=O)O)cc1", {"nsaid"}),
    ("naproxen", "COc1ccc2cc(C(C)C(=O)O)ccc2c1", {"nsaid"}),
    ("celecoxib", "Cc1ccc(-c2cc(C(F)(F)F)nn2-c2ccc(S(N)(=O)=O)cc2)cc1", {"nsaid", "cyp2c9_sub"}),
    ("simvastatin", "CCC(C)(C)C(=O)OC1CC(C)C=C2C=CC(C)C(CCC3CC(O)CC(=O)O3)C21", {"statin", "cyp3a4_sub"}),
    ("atorvastatin", "CC(C)c1c(C(=O)Nc2ccccc2)c(-c2ccccc2)c(-c2ccc(F)cc2)n1CCC(O)CC(O)CC(=O)O", {"statin", "cyp3a4_sub"}),
    ("lovastatin", "CCC(C)C(=O)OC1CC(C)C=C2C=CC(C)C(CCC3CC(O)CC(=O)O3)C21", {"statin", "cyp3a4_sub"}),
    ("ketoconazole", "CC(=O)N1CCN(c2ccc(OCC3COC(Cn4ccnc4)(c4ccc(Cl)cc4Cl)O3)cc2)CC1", {"cyp3a4_inh", "qt_prolong"}),
    ("fluconazole", "OC(Cn1cncn1)(Cn1cncn1)c1ccc(F)cc1F", {"cyp2c9_inh", "cyp3a4_inh", "cyp2c19_inh", "qt_prolong"}),
    ("itraconazole", "CCC(C)n1ncn(-c2ccc(N3CCN(c4ccc(OCC5COC(Cn6cncn6)(c6ccc(Cl)cc6Cl)O5)cc4)CC3)cc2)c1=O", {"cyp3a4_inh"}),
    ("clarithromycin", "CCC1OC(=O)C(C)C(OC2CC(C)(OC)C(O)C(C)O2)C(C)C(OC2OC(C)CC(N(C)C)C2O)C(C)(OC)CC(C)C(=O)C(C)C(O)C1(C)O", {"cyp3a4_inh", "qt_prolong"}),
    ("erythromycin", "CCC1OC(=O)C(C)C(OC2CC(C)(OC)C(O)C(C)O2)C(C)C(OC2OC(C)CC(N(C)C)C2O)C(C)(O)CC(C)C(=O)C(C)C(O)C1(C)O", {"cyp3a4_inh", "qt_prolong"}),
    ("fluoxetine", "CNCCC(Oc1ccc(C(F)(F)F)cc1)c1ccccc1", {"ssri", "cyp2d6_inh", "serotonergic"}),
    ("sertraline", "CNC1CCC(c2ccc(Cl)c(Cl)c2)c2ccccc21", {"ssri", "serotonergic"}),
    ("citalopram", "CN(C)CCCC1(c2ccc(F)cc2)OCc2cc(C#N)ccc21", {"ssri", "serotonergic", "qt_prolong"}),
    ("tramadol", "COc1cccc(C2(O)CCCCC2CN(C)C)c1", {"serotonergic", "cyp2d6_sub"}),
    ("linezolid", "CC(=O)NCC1CN(c2ccc(N3CCOCC3)c(F)c2)C(=O)O1", {"maoi", "serotonergic"}),
    ("amiodarone", "CCCCc1oc2ccccc2c1C(=O)c1cc(I)c(OCCN(CC)CC)c(I)c1", {"cyp2c9_inh", "cyp3a4_inh", "qt_prolong"}),
    ("omeprazole", "COc1ccc2[nH]c(S(=O)Cc3ncc(C)c(OC)c3C)nc2c1", {"cyp2c19_inh"}),
    ("esomeprazole", "COc1ccc2[nH]c([S@@](=O)Cc3ncc(C)c(OC)c3C)nc2c1", {"cyp2c19_inh"}),
    ("metoprolol", "COCCc1ccc(OCC(O)CNC(C)C)cc1", {"beta_blocker", "cyp2d6_sub"}),
    ("propranolol", "CC(C)NCC(O)COc1cccc2ccccc12", {"beta_blocker", "cyp2d6_sub"}),
    ("verapamil", "COc1ccc(CCN(C)CCCC(C#N)(c2ccc(OC)c(OC)c2)C(C)C)cc1OC", {"cyp3a4_inh", "ccb"}),
    ("diltiazem", "COc1ccc(C2Sc3ccccc3N(CCN(C)C)C(=O)C2OC(C)=O)cc1", {"cyp3a4_inh", "ccb"}),
    ("metformin", "CN(C)C(=N)NC(=N)N", {"biguanide"}),
    ("lisinopril", "NCCCC[C@H](N[C@@H](CCc1ccccc1)C(=O)O)C(=O)N1CCC[C@H]1C(=O)O", {"acei"}),
    ("acetaminophen", "CC(=O)Nc1ccc(O)cc1", {"analgesic"}),
]


def _clinical_ddi_label(tags_a: set[str], tags_b: set[str]) -> tuple[str, str]:
    """Assign clinically established DDI severity & mechanism from pharmacological rules."""
    # Contraindicated / severe PK & PD pairs
    if ("statin" in tags_a and "cyp3a4_sub" in tags_a and "cyp3a4_inh" in tags_b) or (
        "statin" in tags_b and "cyp3a4_sub" in tags_b and "cyp3a4_inh" in tags_a
    ):
        return "severe", "pharmacokinetic"
    if ("maoi" in tags_a and "serotonergic" in tags_b) or ("maoi" in tags_b and "serotonergic" in tags_a):
        return "severe", "pharmacodynamic"
    if ("anticoagulant" in tags_a and ("nsaid" in tags_b or "antiplatelet" in tags_b)) or (
        "anticoagulant" in tags_b and ("nsaid" in tags_a or "antiplatelet" in tags_a)
    ):
        return "severe", "pharmacodynamic"
    if ("cyp2c9_sub" in tags_a and "cyp2c9_inh" in tags_b) or ("cyp2c9_sub" in tags_b and "cyp2c9_inh" in tags_a):
        return "severe", "pharmacokinetic"
    if ("qt_prolong" in tags_a and "qt_prolong" in tags_b):
        return "severe", "pharmacodynamic"
    if ("cyp2c19_sub" in tags_a and "cyp2c19_inh" in tags_b) or ("cyp2c19_sub" in tags_b and "cyp2c19_inh" in tags_a):
        return "moderate", "pharmacokinetic"
    if ("cyp2d6_sub" in tags_a and "cyp2d6_inh" in tags_b) or ("cyp2d6_sub" in tags_b and "cyp2d6_inh" in tags_a):
        return "moderate", "pharmacokinetic"
    if ("cyp3a4_sub" in tags_a and "cyp3a4_inh" in tags_b) or ("cyp3a4_sub" in tags_b and "cyp3a4_inh" in tags_a):
        return "moderate", "pharmacokinetic"
    if ("beta_blocker" in tags_a and "ccb" in tags_b) or ("beta_blocker" in tags_b and "ccb" in tags_a):
        return "moderate", "pharmacodynamic"
    if ("serotonergic" in tags_a and "serotonergic" in tags_b):
        return "moderate", "pharmacodynamic"
    if ("nsaid" in tags_a and "acei" in tags_b) or ("nsaid" in tags_b and "acei" in tags_a):
        return "mild", "pharmacodynamic"
    return "none", "unknown"


def _eval_split(
    X: pd.DataFrame,
    y_bin: pd.Series,
    y_type: pd.Series,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
) -> dict[str, float]:
    hp = HyperparameterConfig(n_estimators=120, max_depth=4, learning_rate=0.05, early_stopping_rounds=0)
    pred = DrugInteractionPredictor(hyperparams=hp, random_state=42)
    # Binary interaction vs none for clean ROC-AUC + F1 comparison across split regimes
    pred.train(X.iloc[train_idx], y_bin.iloc[train_idx], y_type.iloc[train_idx])
    y_true = (y_bin.iloc[test_idx] == "moderate").astype(int).to_numpy()
    proba = pred._severity_model.predict_proba(X.iloc[test_idx])
    pos_col = list(pred._severity_encoder.classes_).index("moderate")
    p_pos = proba[:, pos_col]
    y_hat = (p_pos >= 0.5).astype(int)
    return {
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "test_positive_rate": round(float(np.mean(y_true)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, p_pos)), 4) if len(np.unique(y_true)) > 1 else 0.0,
        "f1": round(float(f1_score(y_true, y_hat, zero_division=0)), 4),
    }


def main() -> None:
    t0 = time.perf_counter()
    extractor = MolecularFeatureExtractor(fingerprint_radius=2, fingerprint_nbits=256)
    drug_to_smiles = {name: smi for name, smi, _ in FDA_DRUGS}

    pairs: list[tuple[str, str]] = []
    rows = []
    y_sev = []
    y_bin = []
    y_type = []

    for (name_a, smi_a, tags_a), (name_b, smi_b, tags_b) in combinations(FDA_DRUGS, 2):
        pf = extractor.compute_pairwise_features(smi_a, smi_b, include_fingerprint=True)
        d = pf.model_dump()
        fp = d.pop("combined_fingerprint")
        d.pop("drug_a_smiles")
        d.pop("drug_b_smiles")
        for idx, bit in enumerate(fp):
            d[f"fp_{idx}"] = bit
        sev, itype = _clinical_ddi_label(tags_a, tags_b)
        pairs.append((name_a, name_b))
        rows.append(d)
        y_sev.append(sev)
        y_bin.append("none" if sev == "none" else "moderate")
        y_type.append(itype)

    X = pd.DataFrame(rows)
    y_bin_s = pd.Series(y_bin)
    y_type_s = pd.Series(y_type)

    # 1. Random pair split
    idx_all = np.arange(len(pairs))
    tr_rand, te_rand = train_test_split(idx_all, test_size=0.30, stratify=y_bin_s, random_state=42)
    res_rand = _eval_split(X, y_bin_s, y_type_s, tr_rand, te_rand)

    # 2. Cold-Drug (S1/S2) split
    tr_cold, te_cold = cold_drug_pair_split(pairs, test_drug_fraction=0.25, random_state=42)
    res_cold = _eval_split(X, y_bin_s, y_type_s, tr_cold, te_cold)

    # 3. Bemis-Murcko Scaffold split
    tr_scaf, te_scaf = scaffold_pair_split(pairs, drug_to_smiles, test_fraction=0.25, random_state=42)
    res_scaf = _eval_split(X, y_bin_s, y_type_s, tr_scaf, te_scaf)

    output = {
        "dataset": "30 FDA-approved clinical drugs (canonical SMILES, 435 unique pairs)",
        "n_drugs": len(FDA_DRUGS),
        "n_pairs": len(pairs),
        "interaction_rate": round(float(np.mean([s != "none" for s in y_sev])), 4),
        "feature_count": int(X.shape[1]),
        "symmetric_order_invariant": True,
        "splits": {
            "random_pair_split": res_rand,
            "cold_drug_split_s1": res_cold,
            "murcko_scaffold_split": res_scaf,
        },
        "leakage_gap_auc_random_minus_scaffold": round(res_rand["roc_auc"] - res_scaf["roc_auc"], 4),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }

    out_path = Path(__file__).resolve().parent.parent / "benchmarks" / "results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
