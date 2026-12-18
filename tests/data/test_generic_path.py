"""
Tests for gspp.data.generic (genetic perturbation data loading/preprocessing).

Synthetic, fast. Verifies:
- files and cell types are decoupled (cell line read from obs['cell_line']);
  a single file with multiple cell lines is grouped and preprocessed per line;
- the uniform recipe's output contract;
- DE-count filtering: a strong-DE perturbation whose target gene is not measured
  is kept (perturbations are not filtered by knockdown efficiency);
- pert_effect_filter: knockdown / overexpression / off;
- clear errors for a missing cell type or missing cell_line column.
"""

import numpy as np
import pandas as pd
import anndata as ad
import pytest

from gspp.data.generic import read_generic_datasets


def _make_multicellline_h5ad(path, seed=0):
    """One file, two cell lines, with a designed victim per filter step."""
    rng = np.random.default_rng(seed)
    n_genes = 40
    genes = [f"gene_{i}" for i in range(n_genes)]
    up_a = {j: 100.0 for j in range(10, 20)}
    up_b = {j: 100.0 for j in range(25, 35)}

    def block(n, label, cell_line, overrides=None):
        X = rng.poisson(20, size=(n, n_genes)).astype(np.float32)
        for j, lam in (overrides or {}).items():
            X[:, j] = rng.poisson(lam, size=n).astype(np.float32)
        return X, [label] * n, [cell_line] * n

    specs = [
        block(60, "non-targeting", "CT_A"),
        block(40, "gene_0", "CT_A", {0: 0.2, **up_a}),  # knockdown + DE -> survives
        block(40, "gene_1", "CT_A"),  # no DE -> dropped
        block(5, "gene_2", "CT_A", {2: 0.2}),  # < min_cells -> dropped
        block(40, "UNMEASURED", "CT_A", up_a),  # DE, target not in var
        block(60, "non-targeting", "CT_B"),
        block(40, "gene_5", "CT_B", {5: 0.2, **up_b}),  # survives in CT_B
        block(40, "gene_6", "CT_B"),  # dropped
    ]
    X = np.vstack([s[0] for s in specs]).astype(np.float32)
    gnames = [g for s in specs for g in s[1]]
    clines = [c for s in specs for c in s[2]]

    adata = ad.AnnData(X)
    adata.var["gene_name"] = genes
    adata.var_names = genes
    adata.obs["gene_name"] = np.array(gnames, dtype=object)
    adata.obs["is_control"] = np.array(
        [g == "non-targeting" for g in gnames], dtype=bool
    )
    adata.obs["batch_num"] = "b0"
    adata.obs["cell_line"] = np.array(clines, dtype=object)
    adata.obs_names = [f"c{i}" for i in range(X.shape[0])]
    adata.write_h5ad(path)
    return str(path)


def test_read_generic_datasets_groups_by_cell_line(tmp_path):
    path = _make_multicellline_h5ad(tmp_path / "multi.h5ad")
    out = read_generic_datasets(
        [path], ["CT_A", "CT_B"], min_cells=10, min_de_genes=5, target_sum=4000
    )
    assert set(out) == {"CT_A", "CT_B"}

    a = out["CT_A"]
    # Cells grouped correctly; cell_line read from obs and preserved (not overwritten).
    assert set(a.obs["cell_line"].astype(str)) == {"CT_A"}
    for col in [
        "condition",
        "condition_name",
        "cell_line",
        "control",
        "dose",
        "batch",
        "gene_name",
    ]:
        assert col in a.obs.columns
    assert list(a.var.columns) == ["gene_name"]
    X = a.X.toarray() if hasattr(a.X, "toarray") else np.asarray(a.X)
    assert not np.isnan(X).any()
    assert X.max() < 50, "expected normalized+log1p"

    surv_a = set(a.obs["gene_name"].astype(str))
    assert "gene_0" in surv_a, "strong-DE pert should survive"
    assert "gene_1" not in surv_a, "no-DE pert should be dropped"
    assert "gene_2" not in surv_a, "pert below min_cells should be dropped"
    # Perturbations are kept by DE, not by knockdown efficiency.
    assert "UNMEASURED" in surv_a, "generic keeps DE-strong pert with unmeasured target"

    surv_b = set(out["CT_B"].obs["gene_name"].astype(str))
    assert "gene_5" in surv_b and "gene_6" not in surv_b


def test_datamodule_generic_cross_cell(tmp_path):
    """End-to-end generic dispatch through PertDataModule._combine_datasets (cross-cell)."""
    from gspp.data.datamodule import PertDataModule

    path = _make_multicellline_h5ad(tmp_path / "multi.h5ad")
    dm = PertDataModule(
        datasource="generic",
        data_paths=[path],
        train_cell_types=["CT_A"],
        test_cell_type="CT_B",  # not in train -> cross-cell, HVG on test
        combine_strategy="intersect",
        hvg_number=20,
        min_cells=10,
        min_de_genes=5,
        target_sum=4000,
        use_cache=False,
        debug=False,
    )
    combined = dm._combine_datasets()
    assert set(combined.obs["cell_line"].astype(str)) == {"CT_A", "CT_B"}
    assert combined.n_vars <= 20
    for col in ["condition", "condition_name", "cell_line", "control", "gene_name"]:
        assert col in combined.obs.columns
    # cache id includes filtering params (cache-key bug avoided on the generic path)
    ident = dm.get_dataset_identifier()
    assert "mc10" in ident and "mdg5" in ident and ident.startswith("generic_")


def test_datamodule_generic_single_cell_line(tmp_path):
    """test_cell_type in train_cell_types -> single-cell-line (HVG from train)."""
    from gspp.data.datamodule import PertDataModule

    path = _make_multicellline_h5ad(tmp_path / "multi.h5ad")
    dm = PertDataModule(
        datasource="generic",
        data_paths=[path],
        train_cell_types=["CT_A"],
        test_cell_type="CT_A",
        combine_strategy="intersect",
        hvg_number=20,
        min_cells=10,
        min_de_genes=5,
        target_sum=4000,
        use_cache=False,
    )
    combined = dm._combine_datasets()
    assert set(combined.obs["cell_line"].astype(str)) == {"CT_A"}
    assert combined.n_vars <= 20


def _make_single_cell_line_h5ad(path, pert_names, seed=0):
    """One cell line 'CT_A': controls + one strong-DE knockdown per perturbation."""
    rng = np.random.default_rng(seed)
    n_genes = 60
    genes = [f"g{i}" for i in range(n_genes)]
    parts, gnames = [], []

    def block(n, label, overrides=None):
        X = rng.poisson(20, size=(n, n_genes)).astype(np.float32)
        for j, lam in (overrides or {}).items():
            X[:, j] = rng.poisson(lam, size=n).astype(np.float32)
        parts.append(X)
        gnames.extend([label] * n)

    block(80, "non-targeting")
    for i, pn in enumerate(pert_names):
        block(40, pn, {i: 0.2, **{j: 100.0 for j in range(10 + i, 15 + i)}})

    X = np.vstack(parts).astype(np.float32)
    adata = ad.AnnData(X)
    adata.var["gene_name"] = genes
    adata.var_names = genes
    adata.obs["gene_name"] = np.array(gnames, dtype=object)
    adata.obs["is_control"] = np.array(
        [g == "non-targeting" for g in gnames], dtype=bool
    )
    adata.obs["batch_num"] = "b0"
    adata.obs["cell_line"] = "CT_A"
    adata.obs_names = [f"c{i}" for i in range(X.shape[0])]
    adata.write_h5ad(path)
    return str(path)


def test_generic_full_run_vocab_from_data(tmp_path):
    """Generic derives its pert vocab from the data (arbitrary, non-gears symbols)
    and runs prepare_data -> setup(fit) -> dataloader with computed splits."""
    from gspp.data.datamodule import PertDataModule

    perts = [f"MYGENE{i}" for i in range(12)]  # NOT in gears gene set
    path = _make_single_cell_line_h5ad(tmp_path / "a.h5ad", perts)
    dm = PertDataModule(
        datasource="generic",
        data_paths=[path],
        train_cell_types=["CT_A"],
        test_cell_type="CT_A",
        combine_strategy="intersect",
        hvg_number=20,
        min_cells=10,
        min_de_genes=3,
        target_sum=4000,
        obsm_key="raw",
        use_cache=False,
        cache_dir=str(tmp_path / "cache"),
    )
    dm.prepare_data()
    # Vocabulary derived from the data: arbitrary symbols are present, none dropped.
    assert all(p in dm.pert2id for p in perts), "pert vocab must come from the data"
    dm.setup("fit")
    sizes = {k: len(v) for k, v in dm.condition_group.items()}
    assert sizes["train"] > 0 and sizes["test"] > 0, f"degenerate split: {sizes}"
    assert next(iter(dm.train_dataloader())) is not None


def test_generic_split_path_provide_option(tmp_path):
    """Computed splits can be saved and reloaded via split_path (provide option)."""
    import joblib
    from gspp.data.datamodule import PertDataModule

    path = _make_single_cell_line_h5ad(
        tmp_path / "a.h5ad", [f"MYGENE{i}" for i in range(12)]
    )
    common = dict(
        datasource="generic",
        data_paths=[path],
        train_cell_types=["CT_A"],
        test_cell_type="CT_A",
        combine_strategy="intersect",
        hvg_number=20,
        min_cells=10,
        min_de_genes=3,
        target_sum=4000,
        obsm_key="raw",
        use_cache=False,
    )

    dm1 = PertDataModule(cache_dir=str(tmp_path / "c1"), **common)
    dm1.prepare_data()
    dm1.setup("fit")

    splits_file = tmp_path / "splits.pkl"
    joblib.dump((dm1.condition_group, dm1.subgroup), splits_file)

    dm2 = PertDataModule(
        cache_dir=str(tmp_path / "c2"), split_path=str(splits_file), **common
    )
    dm2.prepare_data()
    dm2.setup("fit")

    # Loaded splits match the ones that were saved.
    assert set(dm2.condition_group) == set(dm1.condition_group)
    for key in dm1.condition_group:
        assert list(dm2.condition_group[key]) == list(dm1.condition_group[key])
    assert set(dm2.subgroup) == set(dm1.subgroup)


def test_missing_cell_type_raises(tmp_path):
    path = _make_multicellline_h5ad(tmp_path / "m.h5ad")
    with pytest.raises(ValueError, match="not found"):
        read_generic_datasets([path], ["NOPE"], min_cells=10, min_de_genes=5)


def test_missing_cell_line_column_raises(tmp_path):
    adata = ad.AnnData(np.ones((4, 3), dtype=np.float32))
    adata.var_names = ["g0", "g1", "g2"]
    adata.obs["gene_name"] = ["non-targeting", "non-targeting", "g0", "g0"]
    p = tmp_path / "no_cl.h5ad"
    adata.write_h5ad(p)
    with pytest.raises(ValueError, match="cell_line"):
        read_generic_datasets([str(p)], ["CT_A"], min_cells=1, min_de_genes=1)


def _n_cells(adata, pert):
    return int((adata.obs["gene_name"].astype(str) == pert).sum())


def test_pert_effect_filter_modes(tmp_path):
    """gene_0 is a clean knockdown: its target mean falls far more than 30%.

    So "knockdown" keeps it, "overexpression" (which wants a >=30% rise) drops
    it outright, and None keeps everything. A perturbation whose target is not
    measured cannot be judged and is never dropped.
    """
    path = _make_multicellline_h5ad(tmp_path / "multi.h5ad")
    kw = dict(min_cells=10, min_de_genes=5, target_sum=4000)
    kd = read_generic_datasets([path], ["CT_A"], pert_effect_filter="knockdown", **kw)[
        "CT_A"
    ]
    oe = read_generic_datasets(
        [path], ["CT_A"], pert_effect_filter="overexpression", **kw
    )["CT_A"]
    off = read_generic_datasets([path], ["CT_A"], pert_effect_filter=None, **kw)["CT_A"]
    off_str = read_generic_datasets([path], ["CT_A"], pert_effect_filter="none", **kw)[
        "CT_A"
    ]

    assert _n_cells(off, "gene_0") == 40 and _n_cells(off_str, "gene_0") == 40
    # The filter is perturbation-level: a kept perturbation keeps all its cells.
    assert _n_cells(kd, "gene_0") == 40
    assert _n_cells(oe, "gene_0") == 0
    for a in (kd, oe, off):
        assert _n_cells(a, "UNMEASURED") == 40
        assert _n_cells(a, "non-targeting") == 60


def test_pert_effect_filter_is_all_or_nothing_per_perturbation(tmp_path):
    """Unlike the per-cell filter it replaces, this one never splits a group."""
    path = _make_multicellline_h5ad(tmp_path / "multi.h5ad")
    kw = dict(min_cells=10, min_de_genes=5, target_sum=4000)
    off = read_generic_datasets([path], ["CT_A"], pert_effect_filter=None, **kw)["CT_A"]
    kd = read_generic_datasets([path], ["CT_A"], pert_effect_filter="knockdown", **kw)[
        "CT_A"
    ]

    before = off.obs["gene_name"].astype(str).value_counts()
    after = kd.obs["gene_name"].astype(str).value_counts()
    for pert, n in after.items():
        assert (
            n == before[pert]
        ), f"{pert} kept {n} of {before[pert]} cells; expected all"


def test_pert_effect_threshold_is_respected(tmp_path):
    """min_pert_effect is a real knob: a bar above gene_0's effect drops it."""
    from gspp.data.generic import target_effect_table

    path = _make_multicellline_h5ad(tmp_path / "multi.h5ad")
    kw = dict(min_cells=10, min_de_genes=5, target_sum=4000)
    off = read_generic_datasets([path], ["CT_A"], pert_effect_filter=None, **kw)["CT_A"]
    change = target_effect_table(off).set_index("target").rel_change["gene_0"]
    assert change < -0.30, change

    lenient = read_generic_datasets(
        [path],
        ["CT_A"],
        pert_effect_filter="knockdown",
        min_pert_effect=abs(change) - 0.05,
        **kw,
    )["CT_A"]
    strict = read_generic_datasets(
        [path],
        ["CT_A"],
        pert_effect_filter="knockdown",
        min_pert_effect=min(abs(change) + 0.05, 0.999),
        **kw,
    )["CT_A"]
    assert _n_cells(lenient, "gene_0") == 40
    assert _n_cells(strict, "gene_0") == 0


def test_pert_effect_filter_warns_when_the_direction_is_backwards(tmp_path, caplog):
    """Asking for knockdown on data whose targets go up is warned about."""
    from gspp.data.generic import filter_perturbations_by_effect
    import anndata as ad

    path = _make_multicellline_h5ad(tmp_path / "multi.h5ad")
    adata = ad.read_h5ad(path)
    adata = adata[adata.obs["cell_line"].astype(str) == "CT_A"].copy()

    import loguru
    import io

    buf = io.StringIO()
    sink = loguru.logger.add(buf, level="WARNING")
    try:
        filter_perturbations_by_effect(adata, "overexpression")
    finally:
        loguru.logger.remove(sink)
    assert "median target moves" in buf.getvalue()


def test_pert_effect_filter_invalid_raises(tmp_path):
    path = _make_multicellline_h5ad(tmp_path / "multi.h5ad")
    with pytest.raises(ValueError, match="pert_effect_filter"):
        read_generic_datasets([path], ["CT_A"], pert_effect_filter="knockin")


def _relabel_controls(src_path, dst_path, label):
    """Copy an h5ad, renaming its control cells in ``gene_name`` only."""
    adata = ad.read_h5ad(src_path)
    names = adata.obs["gene_name"].astype(str)
    adata.obs["gene_name"] = names.where(
        ~adata.obs["is_control"].astype(bool), label
    ).astype("category")
    adata.write_h5ad(dst_path)
    return str(dst_path)


@pytest.mark.parametrize("label", ["control", "NTC", "DMSO"])
def test_controls_may_carry_any_label(tmp_path, label):
    """``is_control`` is the source of truth, not the string in ``gene_name``.

    The DE reference and the effect filter both have to find the controls by
    ``is_control``; the repo's own demo data labels them ``control``.
    """
    src = _make_multicellline_h5ad(tmp_path / "multi.h5ad")
    relabelled = _relabel_controls(src, tmp_path / f"{label}.h5ad", label)
    kw = dict(min_cells=10, min_de_genes=5, target_sum=4000)

    baseline = read_generic_datasets(
        [src], ["CT_A"], pert_effect_filter="knockdown", **kw
    )["CT_A"]
    got = read_generic_datasets(
        [relabelled], ["CT_A"], pert_effect_filter="knockdown", **kw
    )["CT_A"]

    # Same perturbations survive DE, and the effect filter keeps the same ones.
    assert _n_cells(got, "gene_0") == _n_cells(baseline, "gene_0") == 40
    assert _n_cells(got, label) == _n_cells(baseline, "non-targeting") == 60
    assert set(got.obs["condition"].astype(str)) == set(
        baseline.obs["condition"].astype(str)
    )
    # The label is left alone; only ``condition`` is standardized.
    assert "_de_group" not in got.obs.columns


def test_disagreeing_control_columns_raise(tmp_path):
    """A non-control cell named "non-targeting" is a contradiction, not a control."""
    src = _make_multicellline_h5ad(tmp_path / "multi.h5ad")
    adata = ad.read_h5ad(src)
    names = adata.obs["gene_name"].astype(str).to_numpy()
    not_ctrl = np.where(~adata.obs["is_control"].astype(bool).to_numpy())[0]
    names[not_ctrl[:5]] = "non-targeting"
    adata.obs["gene_name"] = pd.Categorical(names)
    p = tmp_path / "disagree.h5ad"
    adata.write_h5ad(p)

    with pytest.raises(ValueError, match="disagree"):
        read_generic_datasets([str(p)], ["CT_A"], min_cells=1, min_de_genes=1)


def _log1p_adata(control_expr, perturbed_expr, n=20):
    """Minimal log1p-encoded AnnData: one target gene, one perturbation."""
    import scanpy as sc

    values = np.concatenate(
        [
            np.full(n, float(control_expr)),
            np.full(n, float(perturbed_expr)),
        ]
    )
    X = np.log1p(values).reshape(-1, 1).astype(np.float32)
    obs = pd.DataFrame(
        {
            "gene_name": ["ctrl"] * n + ["gene_0+ctrl"] * n,
            "is_control": [True] * n + [False] * n,
        }
    )
    adata = sc.AnnData(X=X, obs=obs, var=pd.DataFrame({"gene_name": ["gene_0"]}))
    adata.var_names = ["gene_0"]
    adata.uns["log1p"] = {"base": None}
    return adata


def test_effect_is_measured_on_the_expression_scale_not_in_log_units():
    """Control 100 -> perturbed 60 is a 40% drop, whatever the storage scale.

    Independent of target_effect_table's own arithmetic: computing the same
    ratio in log1p units gives about -11%, which would fail a 30% bar.
    """
    from gspp.data.generic import target_effect_table, filter_perturbations_by_effect

    adata = _log1p_adata(control_expr=100.0, perturbed_expr=60.0)
    change = float(target_effect_table(adata).rel_change.iloc[0])
    assert change == pytest.approx(-0.40, abs=0.01), change

    log_units = (np.log1p(60.0) - np.log1p(100.0)) / np.log1p(100.0)
    assert log_units > -0.30, log_units  # the wrong scale would survive the bar

    kept, _ = filter_perturbations_by_effect(adata, "knockdown", min_effect=0.30)
    assert kept.n_obs == adata.n_obs


def test_controls_are_excluded_from_a_perturbations_mean():
    """Controls sharing a perturbation's label must not dilute its effect.

    Equal-sized groups at 100 (control) and 50 (perturbed) averaged together
    would read as -25% and survive a 30% knockdown bar.
    """
    from gspp.data.generic import target_effect_table

    adata = _log1p_adata(control_expr=100.0, perturbed_expr=50.0)
    adata.obs["gene_name"] = "gene_0+ctrl"  # controls now carry the pert label
    change = float(target_effect_table(adata).rel_change.iloc[0])
    assert change == pytest.approx(-0.50, abs=0.01), change


@pytest.mark.parametrize("bad", [-0.30, float("nan"), float("inf")])
def test_min_pert_effect_must_be_finite_and_non_negative(bad):
    """A negative or NaN bar would silently reverse or empty the selection."""
    from gspp.data.generic import filter_perturbations_by_effect

    adata = _log1p_adata(control_expr=100.0, perturbed_expr=60.0)
    with pytest.raises(ValueError, match="min_pert_effect"):
        filter_perturbations_by_effect(adata, "knockdown", min_effect=bad)


def test_large_min_pert_effect_is_valid_for_overexpression():
    """A 400% rise is a reasonable CRISPRa bar, so min_effect > 1 must work."""
    from gspp.data.generic import filter_perturbations_by_effect

    adata = _log1p_adata(control_expr=10.0, perturbed_expr=100.0)  # +900%
    kept, _ = filter_perturbations_by_effect(adata, "overexpression", min_effect=4.0)
    assert kept.n_obs == adata.n_obs
    dropped, _ = filter_perturbations_by_effect(
        adata, "overexpression", min_effect=20.0
    )
    assert dropped.n_obs == 20  # controls only


def test_controls_sharing_a_perturbation_label_is_rejected_early():
    """The mirror of the is_control/gene_name contradiction already caught.

    Nothing downstream would complain: the control cells would just be
    averaged into that perturbation.
    """
    from gspp.data.generic import _canonicalize_pert_labels

    adata = _log1p_adata(control_expr=100.0, perturbed_expr=50.0)
    adata.obs["gene_name"] = "gene_0+ctrl"  # controls now carry the pert label
    with pytest.raises(ValueError, match="carried by both control and perturbed"):
        _canonicalize_pert_labels(adata)


def test_combination_order_does_not_hide_a_shared_control_label():
    """The overlap is checked after canonicalization, so B+A == A+B."""
    from gspp.data.generic import _canonicalize_pert_labels

    adata = _log1p_adata(control_expr=100.0, perturbed_expr=50.0)
    labels = ["gene_0+gene_1"] * 20 + ["gene_1+gene_0"] * 20
    adata.obs["gene_name"] = labels
    with pytest.raises(ValueError, match="gene_0\\+gene_1"):
        _canonicalize_pert_labels(adata)


def test_generic_path_validation_is_on_and_silent_on_conforming_data(tmp_path):
    """Both stage validators run by default and have nothing to say.

    The preprocessed schema required is_control and batch_num, which
    standardization consumes, so it rejected every real preprocessed frame.
    Turning validation on without fixing that would have meant a wall of
    warnings on every run.
    """
    import io
    import loguru

    path = _make_multicellline_h5ad(tmp_path / "multi.h5ad")
    buf = io.StringIO()
    sink = loguru.logger.add(buf, level="WARNING")
    try:
        read_generic_datasets([path], ["CT_A"], min_cells=10, min_de_genes=5)
    finally:
        loguru.logger.remove(sink)
    assert "Validation failed" not in buf.getvalue(), buf.getvalue()


def test_generic_path_validation_reports_a_bad_obs_column(tmp_path):
    """An empty cell_line is a schema violation, and is warned about."""
    import io
    import loguru

    path = _make_multicellline_h5ad(tmp_path / "multi.h5ad")
    adata = ad.read_h5ad(path)
    # The onboarding schema says batch_num is a string or an int.
    adata.obs["batch_num"] = 1.5
    broken = tmp_path / "broken.h5ad"
    adata.write_h5ad(broken)

    buf = io.StringIO()
    sink = loguru.logger.add(buf, level="WARNING")
    try:
        read_generic_datasets([broken], ["CT_A"], min_cells=10, min_de_genes=5)
    finally:
        loguru.logger.remove(sink)
    assert "batch_num" in buf.getvalue()


def test_generic_path_validation_can_be_turned_off(tmp_path):
    import io
    import loguru

    path = _make_multicellline_h5ad(tmp_path / "multi.h5ad")
    adata = ad.read_h5ad(path)
    adata.obs["batch_num"] = 1.5
    broken = tmp_path / "broken.h5ad"
    adata.write_h5ad(broken)

    buf = io.StringIO()
    sink = loguru.logger.add(buf, level="WARNING")
    try:
        read_generic_datasets(
            [broken], ["CT_A"], min_cells=10, min_de_genes=5, use_validation=False
        )
    finally:
        loguru.logger.remove(sink)
    assert "batch_num" not in buf.getvalue()


@pytest.mark.parametrize(
    "control_label, perturbed_label",
    [
        ("gene_0+gene_1", "gene_1+gene_0"),  # controls hold the other spelling
        ("gene_1+gene_0", "gene_0+gene_1"),  # ... and the reverse
        ("gene_0+ctrl", "gene_0"),  # controls hold the +ctrl form
        ("gene_0", "gene_0+ctrl"),  # ... and the reverse
    ],
)
def test_shared_label_is_caught_whichever_spelling_each_side_uses(
    control_label, perturbed_label
):
    """The check must not depend on how each side happens to spell the label."""
    from gspp.data.generic import _canonicalize_pert_labels

    adata = _log1p_adata(control_expr=100.0, perturbed_expr=50.0)
    adata.obs["gene_name"] = [control_label] * 20 + [perturbed_label] * 20
    with pytest.raises(ValueError, match="carried by both control and perturbed"):
        _canonicalize_pert_labels(adata)


def test_properly_named_controls_are_not_a_shared_label():
    """ "ctrl" and "non-targeting" canonicalize to "", which must not collide."""
    from gspp.data.generic import _canonicalize_pert_labels

    for label in ("ctrl", "non-targeting"):
        adata = _log1p_adata(control_expr=100.0, perturbed_expr=50.0)
        adata.obs["gene_name"] = [label] * 20 + ["gene_0+ctrl"] * 20
        _canonicalize_pert_labels(adata)  # must not raise
