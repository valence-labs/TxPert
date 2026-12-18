"""
Wiring test for the generic path's datamodule + graph + coverage check
(mirrors main.py's datasource=='generic' branch).

Uses real go_top_50 gene symbols as perturbations so coverage passes, on a tiny
synthetic dataset. Full training is exercised by real runs, not here.
"""

import numpy as np
import anndata as ad
import pandas as pd

import gspp.constants as cs
from gspp.data.datamodule import PertDataModule
from gspp.data.graphmodule import GSPGraph
from gspp.data.coverage import check_pert_graph_coverage


def _go_genes(n):
    df = pd.read_csv(cs.DATA_DIR / "graphs" / "go" / "go_top_50.csv")
    genes = sorted(set(df["source"].astype(str)) | set(df["target"].astype(str)))
    return genes[:n]


def _make_h5ad(path, pert_names, seed=0, cell_line="CT_A"):
    rng = np.random.default_rng(seed)
    n_genes = 60
    var_genes = [f"g{i}" for i in range(n_genes)]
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
    adata.var["gene_name"] = var_genes
    adata.var_names = var_genes
    adata.obs["gene_name"] = np.array(gnames, dtype=object)
    adata.obs["is_control"] = np.array(
        [g == "non-targeting" for g in gnames], dtype=bool
    )
    adata.obs["batch_num"] = "b0"
    adata.obs["cell_line"] = cell_line
    adata.obs_names = [f"c{i}" for i in range(X.shape[0])]
    adata.write_h5ad(path)
    return str(path)


def test_generic_datamodule_graph_coverage(tmp_path):
    perts = _go_genes(12)  # real graph genes -> full coverage
    path = _make_h5ad(tmp_path / "a.h5ad", perts)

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
    assert all(p in dm.pert2id for p in perts), "vocab derived from data"

    graph = GSPGraph(
        pert2id=dm.pert2id,
        feat_types=[],
        graph_cfg={"g1": {"graph_type": "go_top_50", "reduce2perts": True}},
        cache_dir=str(tmp_path),
    )
    assert "go_top_50" in graph._configured_graph_types
    assert len(graph.configured_gene_universe()) > 1000

    coverage = check_pert_graph_coverage(
        dm.pert2id.keys(), graph.configured_gene_universe()
    )
    assert coverage == 1.0, "real go genes should be fully represented in go_top_50"


def test_coverage_universe_is_none_for_unmeasurable_graphs(tmp_path):
    """A dense-only graph has no edge list: coverage is unknown (None), not 0."""
    pert2id = {g: i for i, g in enumerate(_go_genes(5))}
    graph = GSPGraph(
        pert2id=pert2id,
        feat_types=[],
        graph_cfg={"g1": {"graph_type": "dense"}},
        cache_dir=str(tmp_path),
    )
    assert graph.configured_gene_universe() is None


def test_coverage_universe_measures_file_graphs_alongside_dense(tmp_path):
    """Mixed configs still measure the file-based graphs."""
    pert2id = {g: i for i, g in enumerate(_go_genes(5))}
    graph = GSPGraph(
        pert2id=pert2id,
        feat_types=[],
        graph_cfg={
            "g1": {"graph_type": "go_top_50", "reduce2perts": True},
            "g2": {"graph_type": "dense"},
        },
        cache_dir=str(tmp_path),
    )
    genes = graph.configured_gene_universe()
    assert genes is not None and len(genes) > 1000
