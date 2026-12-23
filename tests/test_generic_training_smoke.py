"""
End-to-end smoke test for the generic data path through ``main.train``:
datamodule -> graph -> coverage check -> training with validation -> test,
plus a baseline run.

Uses a tiny synthetic h5ad with real GO gene symbols as perturbations and the
repo-bundled ``go_top_50`` graph, so it needs no external data.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest
import gspp.constants as cs
from hydra import compose, initialize_config_dir

from main import train

REPO = Path(__file__).resolve().parents[1]

# Reuse the synthetic-data helpers of the generic coverage test (loaded by path:
# ``tests`` is not a package, and ``data`` would clash with the repo's data/ dir).
_spec = importlib.util.spec_from_file_location(
    "_generic_cov_helpers", REPO / "tests" / "data" / "test_generic_graph_coverage.py"
)
_helpers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_helpers)
_go_genes, _make_h5ad = _helpers._go_genes, _helpers._make_h5ad


@pytest.fixture(autouse=True)
def _local_cache_dirs(tmp_path, monkeypatch):
    """main.train() creates CACHE_DIR/CHECKPOINT_DIR under GSP_BASE_PATH; keep
    them in tmp_path so tests never write into the data root."""
    monkeypatch.setattr(cs, "CACHE_DIR", tmp_path / "gsp_cache")
    monkeypatch.setattr(cs, "CHECKPOINT_DIR", tmp_path / "gsp_cache" / "checkpoints")


def _run(tmp_path: Path, config_name: str, extra_overrides: list[str]) -> dict:
    # Cell line name contains "_" on purpose: condition_name parsing must cope
    # (regression for evaluate()/baselines splitting "{ct}_{cond}_{dose}" on "_").
    h5ad = _make_h5ad(tmp_path / "a.h5ad", _go_genes(12), cell_line="CT_A")
    os.environ.setdefault("WANDB_MODE", "disabled")
    os.environ.setdefault("WANDB_SILENT", "true")
    with initialize_config_dir(version_base="1.3", config_dir=str(REPO / "configs")):
        cfg = compose(
            config_name=config_name,
            overrides=[
                "++datamodule.datasource=generic",
                f"++datamodule.data_paths=[{h5ad}]",
                "datamodule.test_cell_type=CT_A",
                "datamodule.train_cell_types=[CT_A]",
                f"++datamodule.cache_dir={tmp_path / 'cache'}",
                "datamodule.hvg_number=20",
                "datamodule.min_cells=10",
                "datamodule.min_de_genes=3",
                "datamodule.target_sum=4000",
                "datamodule.batch_size=32",
                "datamodule.n_jobs_preprocessing=1",
                f"++graph.cache_dir={tmp_path}",
                "+wandb.mode=disabled",
                *extra_overrides,
            ],
        )
    return train(cfg)


def test_generic_training_runs_validation_and_test(tmp_path, monkeypatch):
    monkeypatch.chdir(REPO)
    metrics = _run(
        tmp_path,
        "config-demo",
        [
            "graph.graph_cfg.graph1.graph_type=go_top_50",
            f"+training.checkpoint.dirpath={tmp_path / 'checkpoints'}",
            "training.precision=32",
            "training.epochs=2",  # > warmup_epochs (1), else cosine T_max == 0
            "training.fully_deterministic=false",
        ],
    )
    assert "val_pearson_delta" in metrics
    assert "test_pearson_delta" in metrics


def test_generic_baseline_runs(tmp_path, monkeypatch):
    """config-baseline has no graphs: coverage is unmeasurable and must not block."""
    monkeypatch.chdir(REPO)
    metrics = _run(tmp_path, "config-baseline", [])
    assert "test_pearson_delta" in metrics
