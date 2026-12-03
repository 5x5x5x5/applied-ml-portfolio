"""GuacaMol / MOSES Generative Molecular Benchmark Metrics via RDKit.

Evaluates generated SMILES sets on Validity, Uniqueness, Novelty,
Internal Diversity (IntDiv1 = 1 - mean pairwise Morgan Tanimoto),
mean QED drug-likeness, and Lipinski Rule-of-5 pass rate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class GenerativeChemistryReport:
    n_generated: int
    n_valid: int
    validity: float
    uniqueness: float
    novelty: float
    internal_diversity_intdiv1: float
    mean_qed: float
    lipinski_pass_rate: float


def evaluate_generated_smiles(
    generated_smiles: Iterable[str],
    reference_train_smiles: Iterable[str],
    max_div_samples: int = 200,
) -> GenerativeChemistryReport:
    """Compute standard GuacaMol / MOSES generative chemistry metrics."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import Descriptors, QED, rdFingerprintGenerator

    gen_list = list(generated_smiles)
    ref_canon: set[str] = set()
    for s in reference_train_smiles:
        if not s or not s.strip():
            continue
        m = Chem.MolFromSmiles(s)
        if m is not None and m.GetNumAtoms() > 0:
            ref_canon.add(Chem.MolToSmiles(m, canonical=True))

    valid_canon: list[str] = []
    valid_mols = []
    for s in gen_list:
        if not s or not s.strip():
            continue
        m = Chem.MolFromSmiles(s)
        if m is not None and m.GetNumAtoms() > 0:
            valid_canon.append(Chem.MolToSmiles(m, canonical=True))
            valid_mols.append(m)

    n_gen = len(gen_list)
    n_valid = len(valid_canon)
    unique_set = set(valid_canon)
    novel_set = unique_set - ref_canon

    # Internal Diversity IntDiv1
    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    uniq_mols = [Chem.MolFromSmiles(s) for s in sorted(unique_set)[:max_div_samples]]
    fps = [fpgen.GetFingerprint(m) for m in uniq_mols if m is not None]
    sims: list[float] = []
    for i in range(len(fps)):
        for j in range(i + 1, len(fps)):
            sims.append(float(DataStructs.TanimotoSimilarity(fps[i], fps[j])))
    int_div = 1.0 - float(np.mean(sims)) if sims else 0.0

    qeds = [float(QED.qed(m)) for m in valid_mols]
    lipinski = [
        (
            Descriptors.MolWt(m) <= 500.0
            and Descriptors.MolLogP(m) <= 5.0
            and Descriptors.NumHDonors(m) <= 5
            and Descriptors.NumHAcceptors(m) <= 10
        )
        for m in valid_mols
    ]

    return GenerativeChemistryReport(
        n_generated=n_gen,
        n_valid=n_valid,
        validity=round(n_valid / max(n_gen, 1), 4),
        uniqueness=round(len(unique_set) / max(n_valid, 1), 4),
        novelty=round(len(novel_set) / max(len(unique_set), 1), 4),
        internal_diversity_intdiv1=round(int_div, 4),
        mean_qed=round(float(np.mean(qeds)) if qeds else 0.0, 4),
        lipinski_pass_rate=round(float(np.mean(lipinski)) if lipinski else 0.0, 4),
    )
