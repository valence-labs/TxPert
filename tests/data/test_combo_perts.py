"""
Combinatorial perturbations ("A+B") on the generic data path.

Covers the three places a combination is handled differently from a single: the
condition label and its dose, the effect filter (every target must respond), and
the split, which holds out whole genes and reports the GEARS subgroups.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import anndata as ad
import joblib
import numpy as np
import pytest

from gspp.data.data_utils import canonicalize_condition, split_pert_targets
from gspp.data.datamodule import PertDataModule
from gspp.data.generic import read_generic_datasets

_spec = importlib.util.spec_from_file_location(
    "_generic_cov_helpers", Path(__file__).with_name("test_generic_graph_coverage.py")
)
_helpers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_helpers)


def _make_combo_h5ad(path, singles, combos, seed=0, cell_line="CT_A", n_cells=40):
    """Synthetic h5ad with single and combination perturbations.

    Every target of a perturbation is knocked down, so nothing is filtered out
    unless a test says otherwise.
    """
    rng = np.random.default_rng(seed)
    gene_names = sorted({g for c in singles + combos for g in split_pert_targets(c)})
    sig_width = 6
    # One distinct signature block per perturbation, so each condition has plenty
    # of differentially expressed genes and survives filtering deterministically.
    extra = [f"filler{i}" for i in range(sig_width * (len(singles) + len(combos)) + 10)]
    var_genes = gene_names + extra
    loc = {g: i for i, g in enumerate(var_genes)}
    parts, labels = [], []

    def block(n, label, knocked_down, sig=None):
        X = rng.poisson(20, size=(n, len(var_genes))).astype(np.float32)
        for g in knocked_down:
            X[:, loc[g]] = 0.0
        if sig is not None:
            X[:, sig : sig + sig_width] = rng.poisson(400, size=(n, sig_width)).astype(
                np.float32
            )
        parts.append(X)
        labels.extend([label] * n)

    block(120, "non-targeting", [])
    for i, label in enumerate(singles + combos):
        block(
            n_cells,
            label,
            split_pert_targets(label),
            sig=len(gene_names) + i * sig_width,
        )

    X = np.vstack(parts).astype(np.float32)
    adata = ad.AnnData(X)
    adata.var["gene_name"] = var_genes
    adata.var_names = var_genes
    adata.obs["gene_name"] = np.array(labels, dtype=object)
    adata.obs["is_control"] = np.array(
        [lab == "non-targeting" for lab in labels], dtype=bool
    )
    adata.obs["batch_num"] = "b0"
    adata.obs["cell_line"] = cell_line
    adata.obs_names = [f"c{i}" for i in range(X.shape[0])]
    adata.write_h5ad(path)
    return str(path)


def _read(path, **kw):
    return read_generic_datasets(
        [path], ["CT_A"], min_cells=10, min_de_genes=3, target_sum=4000, **kw
    )["CT_A"]


# --------------------------------------------------------------------------
# condition labels and dose
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "label,expected",
    [
        ("A", "A+ctrl"),
        ("A+ctrl", "A+ctrl"),
        ("A+B", "A+B"),
        ("B+A", "A+B"),
        ("B+A+ctrl", "A+B"),
        ("ctrl", "ctrl"),
        ("non-targeting", "ctrl"),
    ],
)
def test_canonicalize_condition(label, expected):
    assert canonicalize_condition(label) == expected


def test_combo_conditions_and_dose(tmp_path):
    """A combination keeps both targets; a single still gets "+ctrl"."""
    path = _make_combo_h5ad(
        tmp_path / "combo.h5ad", singles=["A", "B"], combos=["A+B", "B+A"]
    )
    adata = _read(path, pert_effect_filter=None)

    assert set(adata.obs["condition"].astype(str)) == {
        "ctrl",
        "A+ctrl",
        "B+ctrl",
        "A+B",
    }
    # "A+B" and "B+A" are one condition, so the dose has one part per target.
    doses = dict(zip(adata.obs["condition"].astype(str), adata.obs["dose"].astype(str)))
    assert doses["A+B"] == "1+1"
    assert doses["A+ctrl"] == "1+1"


def test_combo_vocabulary_is_per_gene(tmp_path):
    """The perturbation vocabulary holds genes, not combination labels."""
    path = _make_combo_h5ad(tmp_path / "combo.h5ad", singles=["A", "B"], combos=["A+B"])
    dm = PertDataModule(
        datasource="generic",
        data_paths=[path],
        train_cell_types=["CT_A"],
        test_cell_type="CT_A",
        hvg_number=20,
        min_cells=10,
        min_de_genes=3,
        target_sum=4000,
        obsm_key="raw",
        pert_effect_filter=None,
        use_cache=False,
        cache_dir=str(tmp_path / "cache"),
    )
    dm.prepare_data()
    assert {"A", "B"} <= set(dm.pert2id)
    assert "A+B" not in dm.pert2id


# --------------------------------------------------------------------------
# perturbation-effect filter
# --------------------------------------------------------------------------


def test_effect_filter_requires_every_target_of_a_combination_to_respond(tmp_path):
    """A combination is kept only when both of its genes actually moved.

    One responding gene is not enough: a combination whose second target is
    unchanged is not the perturbation the label claims.
    """
    path = _make_combo_h5ad(
        tmp_path / "combo.h5ad", singles=["A", "B"], combos=["A+B"], n_cells=60
    )
    adata = ad.read_h5ad(path)
    # "A+B" responds on A only: B is left well above control level in all of its
    # cells, so the combination is not the double perturbation its label claims.
    combo = np.where(adata.obs["gene_name"].astype(str) == "A+B")[0]
    b_col = list(adata.var_names).index("B")
    adata.X[np.ix_(combo, [b_col])] = 400.0
    adata.write_h5ad(tmp_path / "halfway.h5ad")

    kept = _read(str(tmp_path / "halfway.h5ad"), pert_effect_filter="knockdown")
    unfiltered = _read(str(tmp_path / "halfway.h5ad"), pert_effect_filter=None)

    def n(a, cond):
        return int((a.obs["condition"].astype(str) == cond).sum())

    assert n(unfiltered, "A+B") == 60, "without the filter the combination survives"
    assert n(kept, "A+B") == 0, "B did not respond, so A+B must go entirely"
    assert n(kept, "A+ctrl") == 60, "the single-gene perturbations still respond"


# --------------------------------------------------------------------------
# splits and subgroups
# --------------------------------------------------------------------------


def _dm_for_split(tmp_path, singles, combos, **kw):
    tmp_path = Path(tmp_path)
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = _make_combo_h5ad(tmp_path / "split.h5ad", singles=singles, combos=combos)
    dm = PertDataModule(
        datasource="generic",
        data_paths=[path],
        train_cell_types=["CT_A"],
        test_cell_type="CT_A",
        hvg_number=20,
        min_cells=10,
        min_de_genes=3,
        target_sum=4000,
        obsm_key="raw",
        pert_effect_filter=None,
        use_cache=False,
        cache_dir=str(tmp_path / "cache"),
        **kw,
    )
    dm.prepare_data()
    dm.setup("fit")
    return dm


def test_combo_split_has_no_leakage_and_gears_subgroups(tmp_path):
    singles = [chr(ord("A") + i) for i in range(8)]
    combos = ["A+B", "C+D", "E+F", "A+G", "B+H", "C+E", "D+F", "G+H"]
    dm = _dm_for_split(tmp_path, singles, combos)

    train = set(dm.condition_group["train"]) - {"ctrl"}
    test = set(dm.condition_group["test"])
    subgroups = dm.subgroup["test_subgroup"]

    assert not (train & test), "no condition may be in both train and test"
    assert set(subgroups) == {
        "unseen_single",
        "combo_seen0",
        "combo_seen1",
        "combo_seen2",
    }

    # Held-out genes appear in no training condition at all.
    train_genes = {g for c in train for g in split_pert_targets(c)}
    held_out = {
        g
        for conds in subgroups.values()
        for c in np.asarray(conds).tolist()
        for g in split_pert_targets(c)
    } - train_genes
    assert held_out, "the split must hold out at least one gene"
    for cond in train:
        assert not (set(split_pert_targets(cond)) & held_out)

    # Some combinations must be held out while their genes stay in the fitting
    # data; without those, "both genes seen" could never occur at all, because
    # every other test condition contains a gene the model never sees.
    fitted_genes = {
        g
        for c in set(dm.condition_group["train"]) | set(dm.condition_group["val"])
        for g in split_pert_targets(c)
    }
    held_out_combos = [
        c
        for c in test
        if len(split_pert_targets(c)) > 1
        and all(t in fitted_genes for t in split_pert_targets(c))
    ]
    assert held_out_combos, "no combination was held out with its genes kept"

    # Every test condition is in exactly one subgroup, and in the right one.
    assigned = [c for conds in subgroups.values() for c in np.asarray(conds).tolist()]
    assert sorted(assigned) == sorted(test)
    assert len(assigned) == len(set(assigned))
    for cond in np.asarray(subgroups["unseen_single"]).tolist():
        assert len(split_pert_targets(cond)) == 1
    for n in (0, 1, 2):
        for cond in np.asarray(subgroups[f"combo_seen{n}"]).tolist():
            targets = split_pert_targets(cond)
            assert len(targets) == 2
            assert sum(t in train_genes for t in targets) == n


def test_single_perturbation_split_is_unchanged(tmp_path):
    """Datasets without combinations keep the original condition-wise split."""
    singles = [chr(ord("A") + i) for i in range(8)]
    dm = _dm_for_split(tmp_path, singles, [])
    assert set(dm.subgroup["test_subgroup"]) == {"unseen_cell", "unseen_cell_pert"}


def test_gears_format_split_path_loads_on_generic_path(tmp_path):
    """A GEARS split (train/test/val conditions + subgroups) can be passed in."""
    singles = ["A", "B", "C", "D"]
    combos = ["A+B", "C+D"]
    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    # The published GEARS splits name a combination in their own order, e.g.
    # "UBASH3B+OSR2": "D+C" here must resolve to the canonical "C+D".
    joblib.dump(
        {
            "train": ["A+ctrl", "B+ctrl", "ctrl"],
            "val": ["C+ctrl", "ctrl"],
            "test": ["B+A", "D+C", "D+ctrl"],
        },
        split_dir / "train_test_split.pkl",
    )
    joblib.dump(
        {
            "test_subgroup": {
                "combo_seen2": np.array(["B+A"]),
                "combo_seen1": np.array(["D+C"]),
                "combo_seen0": np.array([]),
                "unseen_single": np.array(["D+ctrl"]),
            }
        },
        split_dir / "subgroup.pkl",
    )

    dm = _dm_for_split(tmp_path, singles, combos, split_path=str(split_dir))
    assert set(dm.condition_group["test"]) == {"A+B", "C+D", "D+ctrl"}
    assert set(np.asarray(dm.subgroup["test_subgroup"]["combo_seen2"]).tolist()) == {
        "A+B"
    }
    assert set(dm.subgroup["test_subgroup"]) == {
        "combo_seen0",
        "combo_seen1",
        "combo_seen2",
        "unseen_single",
    }


def test_combo_split_fractions_are_independent_knobs(tmp_path):
    """combo_test_fraction moves combo_seen2; the gene fraction moves the rest."""
    singles = [chr(ord("A") + i) for i in range(10)]
    combos = ["A+B", "C+D", "E+F", "G+H", "I+J", "A+C", "B+D", "E+G", "F+H", "I+A"]

    def sizes(**kw):
        dm = _dm_for_split(tmp_path / str(sorted(kw.items())), singles, combos, **kw)
        return {k: len(np.asarray(v)) for k, v in dm.subgroup["test_subgroup"].items()}

    few = sizes(combo_gene_test_fraction=1 / 5, combo_test_fraction=0.2)
    many = sizes(combo_gene_test_fraction=1 / 5, combo_test_fraction=0.5)

    # The combination fraction is the knob for combo_seen2 ...
    assert many["combo_seen2"] > few["combo_seen2"]
    # ... and which singles are held out depends only on the gene fraction.
    assert many["unseen_single"] == few["unseen_single"]
    # Holding out more combinations only adds test conditions.
    assert sum(many.values()) > sum(few.values())


# --------------------------------------------------------------------------
# review follow-ups: grouping, fold bounds, validation cell line, unseen_cell
# --------------------------------------------------------------------------


def test_target_order_does_not_split_a_perturbation(tmp_path):
    """ "A+B" and "B+A" are counted as one perturbation, not two.

    Each spelling has too few cells to clear ``min_cells`` alone; together they
    are well over it. Before canonicalization ran ahead of the count, the whole
    perturbation was dropped.
    """
    path = _make_combo_h5ad(
        tmp_path / "order.h5ad",
        singles=["A", "B", "C"],
        combos=["A+B", "B+A"],
        n_cells=15,
    )
    adata = read_generic_datasets(
        [path],
        ["CT_A"],
        min_cells=25,
        min_de_genes=3,
        target_sum=4000,
        pert_effect_filter=None,
    )["CT_A"]

    assert "A+B" in set(adata.obs["condition"].astype(str))
    assert int((adata.obs["condition"].astype(str) == "A+B").sum()) == 30


def test_split_index_beyond_the_combination_fold_count(tmp_path):
    """``split`` indexes each fold count independently.

    The defaults give six gene folds but four combination folds, so split 4 and
    5 are valid for the genes and used to raise IndexError on the combinations.
    """
    singles = [chr(ord("A") + i) for i in range(8)]
    combos = ["A+B", "C+D", "E+F", "A+G", "B+H", "C+E", "D+F", "G+H"]
    for split in (4, 5):
        dm = _dm_for_split(tmp_path / f"s{split}", singles, combos, test_split=split)
        assert set(dm.condition_group["test"])
        assert set(dm.condition_group["train"]) - {"ctrl"}


def test_few_genes_does_not_ask_for_more_folds_than_genes(tmp_path):
    """A screen with fewer genes than folds still splits.

    The default fraction asks for six folds; with four genes KFold used to fail
    with an error about sample counts rather than about the setting.
    """
    dm = _dm_for_split(
        tmp_path, singles=["A", "B", "C", "D"], combos=["A+B", "C+D", "A+C", "B+D"]
    )
    assert set(dm.condition_group["test"])
    assert set(dm.condition_group["train"]) - {"ctrl"}


def test_unseen_cell_only_holds_conditions_training_saw(tmp_path):
    """Every ``unseen_cell`` condition must be in the training conditions.

    "Not randomly held out" is not the same as "in training": a condition can
    be missing because it went to validation, or because it only ever occurs in
    the test cell line.
    """
    singles = [chr(ord("A") + i) for i in range(8)]
    combos = ["A+B", "C+D", "E+F", "A+G", "B+H", "C+E", "D+F", "G+H"]
    train_path = _make_combo_h5ad(
        tmp_path / "train.h5ad", singles=singles, combos=combos, cell_line="CT_A"
    )
    # The test line carries one combination the training line never has.
    test_path = _make_combo_h5ad(
        tmp_path / "test.h5ad",
        singles=singles,
        combos=combos + ["A+H"],
        cell_line="CT_B",
        seed=1,
    )
    dm = PertDataModule(
        datasource="generic",
        data_paths=[train_path, test_path],
        train_cell_types=["CT_A"],
        test_cell_type="CT_B",
        hvg_number=20,
        min_cells=10,
        min_de_genes=3,
        target_sum=4000,
        obsm_key="raw",
        pert_effect_filter=None,
        use_cache=False,
        cache_dir=str(tmp_path / "cache"),
    )
    dm.prepare_data()
    dm.setup("fit")

    train = set(dm.condition_group["train"])
    unseen_cell = set(dm.subgroup["test_subgroup"].get("unseen_cell", []))
    assert unseen_cell <= train, sorted(unseen_cell - train)
    # The test-only combination is classified by its genes, not as unseen_cell.
    assert "A+H" not in unseen_cell
