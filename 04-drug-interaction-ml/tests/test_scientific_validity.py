"""Tests for order-invariant pairwise molecular features and leakage-free DDI splits."""

from __future__ import annotations

import pytest

from drug_interaction.features.molecular_features import MolecularFeatureExtractor
from drug_interaction.models.splits import (
    cold_drug_pair_split,
    murcko_scaffold_smiles,
    scaffold_pair_split,
)

WARFARIN = "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O"
ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
IBUPROFEN = "CC(C)Cc1ccc(C(C)C(=O)O)cc1"
FLUCONAZOLE = "OC(Cn1cncn1)(Cn1cncn1)c1ccc(F)cc1F"


class TestDDIScientificValidity:
    def test_pairwise_features_strictly_order_invariant(self) -> None:
        ext = MolecularFeatureExtractor(fingerprint_radius=2, fingerprint_nbits=256)
        ab = ext.compute_pairwise_features(WARFARIN, ASPIRIN, include_fingerprint=True)
        ba = ext.compute_pairwise_features(ASPIRIN, WARFARIN, include_fingerprint=True)
        assert ab.mw_diff == pytest.approx(ba.mw_diff)
        assert ab.mw_ratio == pytest.approx(ba.mw_ratio)
        assert ab.tpsa_ratio == pytest.approx(ba.tpsa_ratio)
        assert ab.logp_diff == pytest.approx(ba.logp_diff)
        assert ab.tanimoto_similarity == pytest.approx(ba.tanimoto_similarity)
        assert ab.combined_fingerprint == ba.combined_fingerprint

    def test_cold_drug_split_has_zero_entity_leakage(self) -> None:
        drugs = [f"D{i}" for i in range(10)]
        pairs = [(drugs[i], drugs[j]) for i in range(len(drugs)) for j in range(i + 1, len(drugs))]
        tr, te = cold_drug_pair_split(pairs, test_drug_fraction=0.3, random_state=42)
        train_drugs = {d for i in tr for d in pairs[i]}
        # Every test pair must contain at least one drug absent from train_drugs
        for i in te:
            a, b = pairs[i]
            assert (a not in train_drugs) or (b not in train_drugs)

    def test_scaffold_split_has_zero_scaffold_overlap(self) -> None:
        d2s = {
            "warfarin": WARFARIN,
            "aspirin": ASPIRIN,
            "ibuprofen": IBUPROFEN,
            "fluconazole": FLUCONAZOLE,
        }
        names = list(d2s.keys())
        pairs = [(names[i], names[j]) for i in range(len(names)) for j in range(i + 1, len(names))]
        tr, te = scaffold_pair_split(pairs, d2s, test_fraction=0.25, random_state=42)
        train_scafs = {murcko_scaffold_smiles(d2s[d]) for i in tr for d in pairs[i]}
        test_only_drugs = {d for i in te for d in pairs[i]} - {d for i in tr for d in pairs[i]}
        assert len(test_only_drugs) >= 1
        for d in test_only_drugs:
            assert murcko_scaffold_smiles(d2s[d]) not in train_scafs
