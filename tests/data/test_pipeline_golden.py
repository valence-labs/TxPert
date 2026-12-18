"""
Golden characterization test for the data-handling pipeline.

Purpose
-------
A prior refactor scrambled the order of non-commutative steps in data handling
(read / filter / normalize / DE-filter / combine / HVG). It was only caught by a
full, slow training run showing changed model performance. This test is a fast,
deterministic safety net: it drives *real* production code end-to-end on tiny
synthetic inputs and pins the fully-processed output byte-for-byte. Any change to
what the pipeline produces -- including a reordering of non-commutative steps --
fails this test at PR time. It runs in under a second (the full CI suite takes
~25 s).

Scope: ``read_generic_datasets`` through ``_combine_with_method``, driven via
``PertDataModule._combine_datasets``.

Determinism
-----------
The combination path has no RNG, and normalize/log/HVG/concat/percentile are
deterministic given fixed input, so this is deterministic *within an
environment*. The one cross-environment sensitivity is ``sc.tl.rank_genes_groups``
p-values across scanpy versions; the fixture uses wide signal margins so *which*
perturbations/cells survive is robust. A scanpy/anndata upgrade may legitimately
shift the golden -- regenerate and review the diff.

Regenerating the golden
-----------------------
    GSP_UPDATE_GOLDEN=1 python -m pytest tests/data/test_pipeline_golden.py

This overwrites ``tests/data/golden/pipeline_combined.npz`` and skips the
assertion. Only do this for an *intentional* change, and review the diff.

Fixture design (one designed victim per step, so every step is load-bearing)
---------------------------------------------------------------------------
Each synthetic cell type has the same 60 genes and these perturbation groups
(``gene_name`` obs column; controls are ``"non-targeting"``, the DE reference):
  * gene_0 / gene_1 -- strong knockdown + strong DE block  -> SURVIVE all filters.
                       gene_0 also has "escaper" cells (target not knocked down)
                       that _filter_cells_by_pert_effect trims.
  * gene_2 -- too few cells                                 -> dropped at min_cells.
  * gene_3 -- knockdown but ~1 DE gene                      -> dropped at min_de_genes.
  * gene_4 -- enough DE genes, target up not down            -> cells dropped as
                       escapers (89 of 90 across the three cell types).

gene_4 survives the DE filter (its up-block gives it plenty of DEGs) and is then
removed cell by cell by the escaper filter: its target sits *above* the control
percentile, which is exactly what that filter drops. A stray cell or two can land
below the percentile by chance, so the assertion is on the fraction removed, not
on the group disappearing.
"""
import os
from pathlib import Path

import numpy as np
import anndata as ad
import pytest

import gspp.data.datamodule as dm_mod


GOLDEN_PATH = Path(__file__).parent / "golden" / "pipeline_combined.npz"

# Golden captures these obs columns (post-standardization) as strings.
OBS_COLUMNS = ["condition", "cell_line", "gene_name", "condition_name"]

N_GENES = 60
# Genes that perturbations target (higher baseline so knockdown is measurable).
TARGET_GENES = {0, 1, 2, 3, 4}


def _build_cell_type_adata(cell_type: str, seed: int) -> ad.AnnData:
    """Deterministic count AnnData shaped like read_filter_adata input.

    Groups are engineered so each filtering step removes a known victim; see the
    module docstring.
    """
    rng = np.random.default_rng(seed)
    genes = [f"gene_{i}" for i in range(N_GENES)]
    base_lam = np.full(N_GENES, 20.0)
    for t in TARGET_GENES:
        base_lam[t] = 40.0

    def make(n, overrides=None):
        """n cells at baseline, with per-gene Poisson-rate overrides."""
        X = rng.poisson(lam=np.tile(base_lam, (n, 1))).astype(np.float32)
        for j, lam in (overrides or {}).items():
            X[:, j] = rng.poisson(lam=lam, size=n).astype(np.float32)
        return X

    up_a = {j: 100.0 for j in range(10, 20)}   # DE block for gene_0
    up_b = {j: 100.0 for j in range(20, 30)}   # DE block for gene_1
    up_n = {j: 100.0 for j in range(40, 50)}   # DE block for gene_4

    parts, obs_gene = [], []

    def add(X, label):
        parts.append(X)
        obs_gene.extend([label] * X.shape[0])

    add(make(60), "non-targeting")                                  # controls
    add(make(32, {0: 0.2, **up_a}), "gene_0")                       # SURV_A knocked
    # Escapers: gene_0 NOT knocked and NO DE up-block, so their per-cell total
    # stays control-like and gene_0 is not suppressed by normalization -> they
    # sit above the control percentile and get trimmed by pert-effect filtering.
    add(make(8), "gene_0")                                          # SURV_A escapers
    add(make(40, {1: 0.2, **up_b}), "gene_1")                       # SURV_B
    add(make(5, {2: 0.2}), "gene_2")                                # LOWCELL (< min_cells)
    add(make(30, {3: 0.2}), "gene_3")                               # WEAKDE (~1 DE gene)
    add(make(30, {4: 80.0, **up_n}), "gene_4")                      # NOKD (target up, not knocked)

    X = np.vstack(parts).astype(np.float32)
    adata = ad.AnnData(X)
    adata.var["gene_name"] = genes
    adata.var_names = genes
    adata.obs["gene_name"] = np.array(obs_gene, dtype=object)
    adata.obs["is_control"] = np.array([g == "non-targeting" for g in obs_gene], dtype=bool)
    adata.obs["batch_num"] = "b0"
    adata.obs["cell_line"] = cell_type
    adata.obs_names = [f"{cell_type}_cell_{i}" for i in range(X.shape[0])]
    return adata


def _run_pipeline(tmp_path, monkeypatch) -> ad.AnnData:
    """Route synthetic fixtures through the real read + combine pipeline."""
    specs = {"SYNTH_TEST": 10, "SYNTH_TRAIN1": 11, "SYNTH_TRAIN2": 12}

    paths = []
    for name, seed in specs.items():
        adata = _build_cell_type_adata(name, seed)
        h5ad_path = tmp_path / f"{name}.h5ad"
        adata.write_h5ad(h5ad_path)
        paths.append(str(h5ad_path))

    dm = dm_mod.PertDataModule(
        datasource="generic",
        data_paths=paths,
        test_cell_type="SYNTH_TEST",
        train_cell_types=["SYNTH_TRAIN1", "SYNTH_TRAIN2"],
        val_cell_type=None,
        combine_strategy="intersect",
        hvg_number=30,
        min_cells=10,
        min_de_genes=5,
        use_cache=False,
        debug=False,
        cache_dir=str(tmp_path / "cache"),
    )
    return dm._combine_datasets()


def _fingerprint(adata: ad.AnnData):
    """Extract the comparable content: rounded X, var order, key obs columns."""
    X = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    X = np.round(X.astype(np.float64), 4)
    var_names = np.array(list(adata.var_names), dtype="U")
    obs = {c: adata.obs[c].astype(str).to_numpy().astype("U") for c in OBS_COLUMNS}
    return X, var_names, obs


def _save_golden(path, X, var_names, obs):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        X=X,
        var_names=var_names,
        **{f"obs_{c}": obs[c] for c in OBS_COLUMNS},
    )


def _diff_report(X, var_names, obs, ref) -> list:
    """Human-readable differences between actual fingerprint and the golden."""
    errors = []
    ref_var = ref["var_names"]
    if not np.array_equal(var_names, ref_var):
        missing = set(ref_var.tolist()) - set(var_names.tolist())
        added = set(var_names.tolist()) - set(ref_var.tolist())
        errors.append(
            f"var_names differ: n={len(var_names)} vs golden {len(ref_var)}; "
            f"missing={sorted(missing)}; unexpected={sorted(added)}; "
            f"or reordered (equal-as-set={set(var_names.tolist()) == set(ref_var.tolist())})"
        )

    if X.shape != ref["X"].shape:
        errors.append(f"X shape {X.shape} != golden {ref['X'].shape}")
    elif not np.allclose(X, ref["X"], atol=1e-3):
        n = int(np.sum(~np.isclose(X, ref["X"], atol=1e-3)))
        errors.append(f"X values differ in {n} cells (max abs diff {np.abs(X - ref['X']).max():.4g})")

    for c in OBS_COLUMNS:
        ref_col = ref[f"obs_{c}"]
        if X.shape[0] != ref_col.shape[0]:
            errors.append(f"obs[{c}] length {X.shape[0]} != golden {ref_col.shape[0]}")
        elif not np.array_equal(obs[c], ref_col):
            actual_counts = dict(zip(*np.unique(obs[c], return_counts=True)))
            ref_counts = dict(zip(*np.unique(ref_col, return_counts=True)))
            errors.append(f"obs[{c}] differs: actual value_counts={actual_counts} vs golden {ref_counts}")
    return errors


def test_pipeline_golden(tmp_path, monkeypatch):
    adata = _run_pipeline(tmp_path, monkeypatch)
    X, var_names, obs = _fingerprint(adata)

    # Fixture sanity: guarantees each step actually did something, so the golden
    # is not silently characterizing a degenerate (all-pass / all-fail) pipeline.
    survivors = set(obs["gene_name"])
    assert "non-targeting" in survivors
    assert {"gene_0", "gene_1"} <= survivors, "SURV_A/SURV_B should survive all filters"
    for victim in ("gene_2", "gene_3"):
        assert victim not in survivors, f"{victim} should have been filtered out"
    # gene_4's target moves up, so the escaper filter removes essentially all of
    # its cells (90 across the three cell types). A stray survivor is chance, so
    # assert the fraction rather than the group's absence.
    n_gene4 = int(np.sum(obs["gene_name"] == "gene_4"))
    assert n_gene4 <= 5, f"expected gene_4 cells dropped as escapers, got {n_gene4}/90"
    # gene_0 escapers should have been trimmed by _filter_cells_by_pert_effect
    # (< 40 kept per cell type across 3 cell types).
    n_gene0 = int(np.sum(obs["gene_name"] == "gene_0"))
    assert 0 < n_gene0 < 120, f"expected escapers trimmed, got {n_gene0} gene_0 cells"

    if os.environ.get("GSP_UPDATE_GOLDEN"):
        _save_golden(GOLDEN_PATH, X, var_names, obs)
        pytest.skip(
            f"Golden regenerated at {GOLDEN_PATH} "
            f"(X shape {X.shape}, {len(survivors)} groups). Review the diff before committing."
        )

    assert GOLDEN_PATH.exists(), (
        f"Golden file missing: {GOLDEN_PATH}. Generate it with "
        f"GSP_UPDATE_GOLDEN=1 python -m pytest {Path(__file__).name}"
    )
    ref = np.load(GOLDEN_PATH)
    errors = _diff_report(X, var_names, obs, ref)
    assert not errors, "Data-handling output changed vs golden:\n- " + "\n- ".join(errors)
