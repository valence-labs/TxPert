"""
Tests for gspp.data.generic (genetic perturbation data loading/preprocessing).

Synthetic, fast. Verifies:
- files and cell types are decoupled (cell line read from obs['cell_line']);
  a single file with multiple cell lines is grouped and preprocessed per line;
- the uniform recipe's output contract;
- DE-count filtering: a strong-DE perturbation whose target gene is not measured
  is kept (perturbations are not filtered by knockdown efficiency);
- escaper_filter: knockdown / overexpression / off;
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
        block(40, "gene_1", "CT_A"),                    # no DE -> dropped
        block(5, "gene_2", "CT_A", {2: 0.2}),           # < min_cells -> dropped
        block(40, "UNMEASURED", "CT_A", up_a),          # DE, target not in var
        block(60, "non-targeting", "CT_B"),
        block(40, "gene_5", "CT_B", {5: 0.2, **up_b}),  # survives in CT_B
        block(40, "gene_6", "CT_B"),                    # dropped
    ]
    X = np.vstack([s[0] for s in specs]).astype(np.float32)
    gnames = [g for s in specs for g in s[1]]
    clines = [c for s in specs for c in s[2]]

    adata = ad.AnnData(X)
    adata.var["gene_name"] = genes
    adata.var_names = genes
    adata.obs["gene_name"] = np.array(gnames, dtype=object)
    adata.obs["is_control"] = np.array([g == "non-targeting" for g in gnames], dtype=bool)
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
    for col in ["condition", "condition_name", "cell_line", "control", "dose", "batch", "gene_name"]:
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
    adata.obs["is_control"] = np.array([g == "non-targeting" for g in gnames], dtype=bool)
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

    path = _make_single_cell_line_h5ad(tmp_path / "a.h5ad", [f"MYGENE{i}" for i in range(12)])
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


def test_escaper_filter_modes(tmp_path):
    """gene_0 is a clean knockdown (target ~0): kept by "knockdown", entirely
    dropped by "overexpression" (target never above controls), kept by None.
    Perturbations with an unmeasured target are never filtered."""
    path = _make_multicellline_h5ad(tmp_path / "multi.h5ad")
    kw = dict(min_cells=10, min_de_genes=5, target_sum=4000)
    kd = read_generic_datasets([path], ["CT_A"], escaper_filter="knockdown", **kw)["CT_A"]
    oe = read_generic_datasets([path], ["CT_A"], escaper_filter="overexpression", **kw)["CT_A"]
    off = read_generic_datasets([path], ["CT_A"], escaper_filter=None, **kw)["CT_A"]
    off_str = read_generic_datasets([path], ["CT_A"], escaper_filter="none", **kw)["CT_A"]

    assert _n_cells(off, "gene_0") == 40 and _n_cells(off_str, "gene_0") == 40
    assert _n_cells(kd, "gene_0") == 40
    assert _n_cells(oe, "gene_0") == 0
    for a in (kd, oe, off):
        assert _n_cells(a, "UNMEASURED") == 40
        assert _n_cells(a, "non-targeting") == 60


def test_escaper_filter_invalid_raises(tmp_path):
    path = _make_multicellline_h5ad(tmp_path / "multi.h5ad")
    with pytest.raises(ValueError, match="escaper_filter"):
        read_generic_datasets([path], ["CT_A"], escaper_filter="knockin")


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

    The DE reference and the escaper filter both have to find the controls by
    ``is_control``; the repo's own demo data labels them ``control``.
    """
    src = _make_multicellline_h5ad(tmp_path / "multi.h5ad")
    relabelled = _relabel_controls(src, tmp_path / f"{label}.h5ad", label)
    kw = dict(min_cells=10, min_de_genes=5, target_sum=4000)

    baseline = read_generic_datasets([src], ["CT_A"], escaper_filter="knockdown", **kw)["CT_A"]
    got = read_generic_datasets([relabelled], ["CT_A"], escaper_filter="knockdown", **kw)["CT_A"]

    # Same perturbations survive DE, and the escaper filter keeps the same cells.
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
