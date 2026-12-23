"""
Highly variable gene selection runs on the normalized, log-transformed data once.

An earlier version applied normalize + log1p a second time before
``highly_variable_genes``. That double transform picked a different gene set; it
is the one behind the paper's numbers and the released data, which is why the
released checkpoints come with their data already HVG-selected. Fresh runs select
on the single-log data, and this test pins that.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import scanpy as sc

from gspp.data.data_utils import normalize_and_log_transform
from gspp.data.datamodule import PertDataModule
from gspp.data.generic import read_generic_datasets

_spec = importlib.util.spec_from_file_location(
    "_generic_cov_helpers", Path(__file__).with_name("test_generic_graph_coverage.py")
)
_helpers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_helpers)

HVG = 20


def _generic_dm(raw, tmp_path, **kw):
    return PertDataModule(
        datasource="generic",
        data_paths=[raw],
        train_cell_types=["CT_A"],
        test_cell_type="CT_A",
        hvg_number=HVG,
        min_cells=10,
        min_de_genes=3,
        target_sum=4000,
        obsm_key="raw",
        xtraining_strategy="train_together_implicit",
        cache_dir=str(tmp_path / "cache"),
        **kw,
    )


def _expected_hvgs(raw, double_log: bool) -> set:
    adata = read_generic_datasets(
        [raw], ["CT_A"], min_cells=10, min_de_genes=3, target_sum=4000
    )["CT_A"]
    if double_log:
        adata = normalize_and_log_transform(adata.copy(), 4000)
    sc.pp.highly_variable_genes(adata, n_top_genes=HVG, subset=True)
    return set(adata.var_names)


def test_hvgs_selected_on_single_log(tmp_path):
    raw = _helpers._make_h5ad(tmp_path / "raw.h5ad", _helpers._go_genes(12))
    dm = _generic_dm(raw, tmp_path)
    dm.prepare_data()
    assert set(dm.adata.var_names) == _expected_hvgs(raw, double_log=False)


def test_fixture_distinguishes_the_two_selections(tmp_path):
    """Guard: the assertion above would pass trivially if both agreed."""
    raw = _helpers._make_h5ad(tmp_path / "raw.h5ad", _helpers._go_genes(12))
    assert _expected_hvgs(raw, True) != _expected_hvgs(raw, False)
