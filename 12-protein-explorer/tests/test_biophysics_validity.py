"""Tests verifying Uversky Charge-Hydropathy disorder separation of globular vs IDP proteins."""

from __future__ import annotations

from protein_explorer.analysis.structure_predictor import predict_disorder


def test_uversky_disorder_separates_globular_from_idp(
    hemoglobin_alpha: str, lysozyme: str, disordered_sequence: str
) -> None:
    d_hba = predict_disorder(hemoglobin_alpha)
    d_lys = predict_disorder(lysozyme)
    d_idp = predict_disorder(disordered_sequence)
    assert d_hba.fraction_disordered < 0.15
    assert d_lys.fraction_disordered < 0.15
    assert d_idp.fraction_disordered > 0.70
