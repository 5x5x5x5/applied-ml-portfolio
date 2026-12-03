"""Tests verifying real RDKit molecular descriptors and PAINS structural alert screening."""

from __future__ import annotations

import pytest

from pharma_agents.tools.molecule_tool import _parse_smiles_lightweight


class TestRDKitMoleculeTool:
    def test_exact_aspirin_and_aromatic_benzene_descriptors(self) -> None:
        aspirin = _parse_smiles_lightweight("CC(=O)Oc1ccccc1C(=O)O")
        assert aspirin["backend"] == "rdkit"
        assert aspirin["molecular_weight"] == pytest.approx(180.16, abs=0.1)
        assert 0.4 <= aspirin["qed"] <= 0.7

        benzene = _parse_smiles_lightweight("c1ccccc1")
        assert benzene["molecular_weight"] == pytest.approx(78.11, abs=0.1)
        assert benzene["num_rings"] == 1

    def test_pains_alert_flagged_on_known_rhodanine_scaffold(self) -> None:
        # Classic PAINS ene-rhodanine scaffold
        rhodanine = _parse_smiles_lightweight("O=C1NC(=S)SC1=Cc1ccccc1")
        assert len(rhodanine["pains_alerts"]) >= 1
        # Clean drug (aspirin) should have zero PAINS alerts
        aspirin = _parse_smiles_lightweight("CC(=O)Oc1ccccc1C(=O)O")
        assert aspirin["pains_alerts"] == []
