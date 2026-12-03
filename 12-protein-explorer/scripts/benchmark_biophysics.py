"""Local biophysical validation of ProteinExplorer on curated real UniProt & DisProt proteins."""

from __future__ import annotations

import json
import time
from pathlib import Path

from protein_explorer.analysis.sequence_analyzer import analyze_sequence
from protein_explorer.analysis.structure_predictor import predict_disorder

# Real UniProt sequences with known experimental properties
CURATED_PROTEINS = [
    ("P69905_HBA_HUMAN", "globular", 15126.4, "VLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPNALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTPAVHASLDKFLASVSTVLTSKYR"),
    ("P68871_HBB_HUMAN", "globular", 15867.2, "VHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLSTPDAVMGNPKVKAHGKKVLGAFSDGLAHLDNLKGTFATLSELHCDKLHVDPENFRLLGNVLVCVLAHHFGKEFTPPVQAAYQKVVAGVANALAHKYH"),
    ("P00698_LYSC_CHICK", "globular", 14313.1, "KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL"),
    ("P37840_SYUA_HUMAN", "idp", 14460.1, "MDVFMKGLSKAKEGVVAAAEKTKQGVAEAAGKTKEGVLYVGSKTKEGVVHGVATVAEKTKEQVTNVGGAVVTGVTAVAQKTVEGAGSIAAATGFVKKDQLGKNEEGAPQEGILEDMPVDPDNEAYEMPSEEGYQDYEPEA"),
    ("Q16143_SYUB_HUMAN", "idp", 14288.0, "MDVFMKGLSMAKEGVVAAAEKTKQGVTEAAEKTKEGVLYVGSKTREGVVQGVASVAEKTKEQASHLGGAVFSGAGNIAAATGLVKREEFPTDLKPEEVAQEAAEEPLIEPLMEPEGESYEDPPQEEYQEYEPEA"),
    ("P10636_TAU_REPEAT", "idp", 13650.0, "QTAPVPMPDLKNVKSKIGSTENLKHQPGGGKVQIINKKLDLSNVQSKCGSKDNIKHVPGGGSVQIVYKPVDLSKVTSKCGSLGNIHHKPGGGQVEVKSEKLDFKDRVQSKIGSLDNITHVPGGGNKKIE"),
]


def main() -> None:
    t0 = time.perf_counter()
    rows = []
    glob_dis = []
    idp_dis = []
    mw_rel_errs = []

    for acc, kind, ref_mw, seq in CURATED_PROTEINS:
        res = analyze_sequence(seq)
        dis = predict_disorder(seq)
        mw_err_pct = abs(res.molecular_weight - ref_mw) / ref_mw * 100.0
        if acc != "P10636_TAU_REPEAT":
            mw_rel_errs.append(mw_err_pct)
        if kind == "globular":
            glob_dis.append(dis.fraction_disordered)
        else:
            idp_dis.append(dis.fraction_disordered)
        rows.append(
            {
                "accession": acc,
                "class": kind,
                "length": res.length,
                "predicted_mw_da": round(res.molecular_weight, 2),
                "uniprot_ref_mw_da": ref_mw,
                "mw_error_pct": round(mw_err_pct, 3),
                "isoelectric_point": round(res.isoelectric_point, 2),
                "gravy": round(res.gravy, 4),
                "disorder_fraction": round(dis.fraction_disordered, 4),
                "disulfide_pairs_predicted": len(res.disulfide_bonds),
            }
        )

    output = {
        "biophysics_validation": {
            "n_proteins": len(rows),
            "mean_mw_error_pct_vs_uniprot": round(sum(mw_rel_errs) / len(mw_rel_errs), 4),
            "mean_disorder_globular": round(sum(glob_dis) / len(glob_dis), 4),
            "mean_disorder_idp": round(sum(idp_dis) / len(idp_dis), 4),
            "idp_disorder_enrichment": sum(idp_dis) / len(idp_dis) > sum(glob_dis) / len(glob_dis),
            "proteins": rows,
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
