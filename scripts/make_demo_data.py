"""Regenerate the synthetic demo data in ``data/demo/source/``.

Three cell lines (AAA, BBB, CCC) of 60 genes and 24 perturbations plus a
control, drawn from negative binomials whose parameters were fitted to 60 real
Norman genes. Nothing here is real data: the gene names are borrowed so the
files look like a genuine screen, and no perturbed gene is among the measured
ones, which is why the demo configs set ``pert_effect_filter: null``.

The files are tracked in git, so this only needs running if the format
changes. Writing them is deterministic (fixed seed), so a rerun that changes
the bytes means something about the format moved.

    uv run python scripts/make_demo_data.py [--out data/demo/source]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc


# Negative-binomial (n, p) per gene, fitted to 60 genes of the Norman data
n_p = np.array(
    [
        [1.65276623, 0.91577858],
        [6.66972637, 0.96102434],
        [3.94654393, 0.65415472],
        [1.15082073, 0.89780164],
        [1.05697906, 0.7935403],
        [1.54961276, 0.79483104],
        [4.77368975, 0.80566025],
        [1.72875845, 0.83726913],
        [3.66906762, 0.77315676],
        [1.17384136, 0.89242339],
        [7.1945982, 0.94558787],
        [2.84852695, 0.81900656],
        [3.18538308, 0.9248051],
        [1.00741851, 0.82176632],
        [4.23635912, 0.35821331],
        [4.70094633, 0.85714144],
        [4.16018772, 0.91459078],
        [4.34638119, 0.52521825],
        [1.86767936, 0.72106177],
        [2.80115795, 0.6852721],
        [4.11743593, 0.55186588],
        [1.83989775, 0.85421777],
        [2.0550344, 0.91577667],
        [2.33619976, 0.86519516],
        [4.68258095, 0.97460759],
        [2.25956035, 0.86737353],
        [4.99113989, 0.91260052],
        [4.99809647, 0.75578761],
        [5.79593801, 0.82067102],
        [3.00016594, 0.9546563],
        [4.46984053, 0.69140768],
        [3.52975082, 0.92979914],
        [1.63646483, 0.92535901],
        [7.88766432, 0.92679775],
        [5.12986755, 0.93357438],
        [2.96881175, 0.95190477],
        [5.93940067, 0.93469095],
        [4.73617744, 0.18264061],
        [4.37958527, 0.86826152],
        [2.67136431, 0.8222456],
        [4.36543989, 0.87170374],
        [2.1281178, 0.922414],
        [4.81167459, 0.94770712],
        [3.62992287, 0.92767555],
        [3.36865664, 0.94039905],
        [4.08081722, 0.88113534],
        [5.66857433, 0.82667536],
        [7.26053524, 0.9497059],
        [4.07395315, 0.96209663],
        [4.82175207, 0.34620988],
        [4.99654055, 0.90804249],
        [4.53196573, 0.20626596],
        [4.4399147, 0.81475073],
        [1.97455418, 0.93867522],
        [2.13227057, 0.94336963],
        [4.69645071, 0.96141207],
        [5.49143124, 0.93791556],
        [2.32574415, 0.83984798],
        [5.40252733, 0.85489422],
        [3.98520517, 0.95804989],
    ]
)

# var info
ens_id = [
    "ENSG00000237491",
    "ENSG00000228794",
    "ENSG00000188976",
    "ENSG00000187961",
    "ENSG00000188290",
    "ENSG00000187608",
    "ENSG00000078808",
    "ENSG00000176022",
    "ENSG00000160087",
    "ENSG00000131584",
    "ENSG00000169972",
    "ENSG00000127054",
    "ENSG00000107404",
    "ENSG00000162576",
    "ENSG00000175756",
    "ENSG00000221978",
    "ENSG00000224870",
    "ENSG00000242485",
    "ENSG00000160072",
    "ENSG00000197785",
    "ENSG00000160075",
    "ENSG00000228594",
    "ENSG00000197530",
    "ENSG00000248333",
    "ENSG00000189339",
    "ENSG00000008128",
    "ENSG00000008130",
    "ENSG00000078369",
    "ENSG00000162585",
    "ENSG00000157933",
    "ENSG00000157916",
    "ENSG00000116213",
    "ENSG00000235169",
    "ENSG00000130764",
    "ENSG00000116198",
    "ENSG00000169598",
    "ENSG00000198912",
    "ENSG00000116251",
    "ENSG00000116237",
    "ENSG00000097021",
    "ENSG00000162408",
    "ENSG00000204859",
    "ENSG00000162413",
    "ENSG00000116273",
    "ENSG00000041988",
    "ENSG00000007923",
    "ENSG00000171735",
    "ENSG00000049245",
    "ENSG00000049246",
    "ENSG00000116288",
    "ENSG00000142599",
    "ENSG00000074800",
    "ENSG00000171612",
    "ENSG00000188807",
    "ENSG00000171608",
    "ENSG00000231789",
    "ENSG00000171603",
    "ENSG00000178585",
    "ENSG00000162441",
    "ENSG00000173614",
]

gene_symbol = [
    "LINC01409",
    "LINC01128",
    "NOC2L",
    "KLHL17",
    "HES4",
    "ISG15",
    "SDF4",
    "B3GALT6",
    "UBE2J2",
    "ACAP3",
    "PUSL1",
    "INTS11",
    "DVL1",
    "MXRA8",
    "AURKAIP1",
    "CCNL2",
    "MRPL20-AS1",
    "MRPL20",
    "ATAD3B",
    "ATAD3A",
    "SSU72",
    "FNDC10",
    "MIB2",
    "CDK11B",
    "SLC35E2B",
    "CDK11A",
    "NADK",
    "GNB1",
    "FAAP20",
    "SKI",
    "RER1",
    "WRAP73",
    "SMIM1",
    "LRRC47",
    "CEP104",
    "DFFB",
    "C1orf174",
    "RPL22",
    "ICMT",
    "ACOT7",
    "NOL9",
    "ZBTB48",
    "KLHL21",
    "PHF13",
    "THAP3",
    "DNAJC11",
    "CAMTA1",
    "VAMP3",
    "PER3",
    "PARK7",
    "RERE",
    "ENO1",
    "SLC25A33",
    "TMEM201",
    "PIK3CD",
    "PIK3CD-AS2",
    "CLSTN1",
    "CTNNBIP1",
    "LZIC",
    "NMNAT1",
]

var = pd.DataFrame({"ensembl_gene_id": ens_id, "gene_name": gene_symbol})


def build() -> dict:
    """Return {cell_line: AnnData}, deterministically."""
    # make mock obs
    # gene_name	is_control	batch_num	cell_line
    np.random.seed(0)

    GENES = [
        "NAF1",
        "TIMM9",
        "HUS1",
        "DDX41",
        "RPP14",
        "UBL5",
        "BUB1",
        "SS18L2",
        "ADAT3",
        "SMARCB1",
        "AAAS",
        "ZNF763",
        "AATF",
        "AARS2",
        "NIFK",
        "METTL3",
        "PSMB5",
        "BANF1",
        "CD8B",
        "EIF4E",
        "H2AFZ",
        "EEF1G",
        "DNAJA1",
        "LSG1",
    ]
    NGENES = len(GENES)
    NBATCH = 3
    obses = {}
    Xes = {}
    obsms = {}
    for ct in ["AAA", "BBB", "CCC"]:
        obses[ct] = pd.DataFrame(
            {
                "gene_name": (GENES + ["control"]) * NBATCH,
                "cell_line": [ct] * NBATCH * (NGENES + 1),
                "batch_num": [1] * (NGENES + 1)
                + [2] * (NGENES + 1)
                + [3] * (NGENES + 1),
                "is_control": ([False] * NGENES + [True]) * NBATCH,
            }
        )
        X = np.random.negative_binomial(
            n_p[:, 0], n_p[:, 1], size=(3 * (NGENES + 1), n_p.shape[0])
        )
        # if columns are all 0, replace with alternating 0,1,2
        for i in range(X.shape[1]):
            if np.all(X[:, i] == 0):
                X[:, i] = np.tile([0, 1, 2, 0], NBATCH * (NGENES + 1) // 4 + 1)[
                    : NBATCH * (NGENES + 1)
                ]
        Xes[ct] = X
        obsms[ct] = np.random.normal(0, 1, size=(3 * (NGENES + 1), n_p.shape[0] // 2))

    adatas = {}
    for ct in Xes:
        adatas[ct] = sc.AnnData(
            Xes[ct], obs=obses[ct], obsm={"scvi": obsms[ct]}, var=var.copy()
        )
    return adatas


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("data/demo/source"),
        help="directory to write <cell_line>.h5ad into",
    )
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for ct, adata in build().items():
        path = args.out / f"{ct}.h5ad"
        adata.write_h5ad(path, compression=None)
        print(f"wrote {path} ({adata.n_obs} cells x {adata.n_vars} genes)")


if __name__ == "__main__":
    main()
