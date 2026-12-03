"""Tests for GuacaMol/MOSES generative chemistry metrics."""

from __future__ import annotations

from molecule_gen.chemistry.benchmark_metrics import evaluate_generated_smiles


def test_guacamol_metrics_on_mixed_smiles() -> None:
    train = ["CC(=O)Oc1ccccc1C(=O)O", "CCO"]
    generated = [
        "CC(=O)Oc1ccccc1C(=O)O",  # valid, in train
        "CC(=O)Nc1ccc(O)cc1",  # valid, novel (acetaminophen)
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",  # valid, novel (ibuprofen)
        "INVALID_SMILES(((",  # invalid
        "",  # empty -> invalid
    ]
    rep = evaluate_generated_smiles(generated, train)
    assert rep.n_generated == 5
    assert rep.n_valid == 3
    assert rep.validity == 0.6
    assert rep.uniqueness == 1.0
    assert rep.novelty == round(2 / 3, 4)
    assert rep.internal_diversity_intdiv1 > 0.5
    assert rep.lipinski_pass_rate == 1.0
