"""Domain-valid data splitting strategies for Drug-Drug Interaction (DDI) ML.

Random pair splitting causes severe entity leakage because both drugs in a test
pair commonly appear in training pairs. Implements standard DDI evaluation splits:
- Bemis-Murcko scaffold extraction via RDKit
- Cold-Drug (S1) split: test pairs contain at least one drug unseen during training
- Scaffold-Grouped split: train and test drug sets share zero Bemis-Murcko scaffolds
"""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence

import numpy as np


def murcko_scaffold_smiles(smiles: str) -> str:
    """Return canonical Bemis-Murcko scaffold SMILES (or canonical SMILES if acyclic)."""
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    return scaffold if scaffold else Chem.MolToSmiles(mol, canonical=True)


def cold_drug_pair_split(
    pairs: Sequence[tuple[str, str]],
    test_drug_fraction: float = 0.25,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Split drug pairs into train (seen-seen) and test (at least one unseen drug, S1/S2).

    Guarantees zero overlap between held-out cold drugs and the training set.
    """
    rng = np.random.default_rng(random_state)
    all_drugs = sorted({d for pair in pairs for d in pair})
    n_test_drugs = max(1, int(round(len(all_drugs) * test_drug_fraction)))
    test_drugs = set(rng.choice(all_drugs, size=n_test_drugs, replace=False).tolist())

    train_idx: list[int] = []
    test_idx: list[int] = []
    for i, (a, b) in enumerate(pairs):
        if a in test_drugs or b in test_drugs:
            test_idx.append(i)
        else:
            train_idx.append(i)
    return np.array(train_idx, dtype=int), np.array(test_idx, dtype=int)


def scaffold_pair_split(
    pairs: Sequence[tuple[str, str]],
    drug_to_smiles: dict[str, str],
    test_fraction: float = 0.25,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Split drug pairs so training drugs and held-out drugs share zero Bemis-Murcko scaffolds."""
    scaffold_to_drugs: dict[str, list[str]] = defaultdict(list)
    for drug, smi in sorted(drug_to_smiles.items()):
        scaf = murcko_scaffold_smiles(smi)
        scaffold_to_drugs[scaf].append(drug)

    scaffolds = list(scaffold_to_drugs.keys())
    rng = np.random.default_rng(random_state)
    rng.shuffle(scaffolds)

    target_test_drugs = max(1, int(round(len(drug_to_smiles) * test_fraction)))
    test_drugs: set[str] = set()
    for scaf in scaffolds:
        if len(test_drugs) >= target_test_drugs:
            break
        test_drugs.update(scaffold_to_drugs[scaf])

    train_idx: list[int] = []
    test_idx: list[int] = []
    for i, (a, b) in enumerate(pairs):
        if a in test_drugs or b in test_drugs:
            test_idx.append(i)
        else:
            train_idx.append(i)
    return np.array(train_idx, dtype=int), np.array(test_idx, dtype=int)
