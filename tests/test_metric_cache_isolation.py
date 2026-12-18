"""The cached control/perturbation means must not leak between training runs.

``CELL_TYPE_MEAN_CONTROL`` and ``PERT_MEANS`` are keyed by cell type alone, so
a second run over the same cell line in one process -- a sweep driven from
Python, or two tests in a row -- would otherwise score its deltas against the
first run's baseline. That inflates every ``*_delta`` metric without touching
the training losses, which makes it easy to miss.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import gspp.constants as cs
from gspp.metrics import (
    CELL_TYPE_MEAN_CONTROL,
    PERT_MEANS,
    compute_mean_control,
    reset_metric_caches,
)


def _tiny_adata(n_genes: int, value: float):
    import anndata

    n = 6
    X = np.full((n, n_genes), value, dtype=np.float32)
    obs = pd.DataFrame(
        {
            cs.CELL_TYPE: ["AAA"] * n,
            cs.CONDITION: [cs.CONTROL_LABEL] * n,
            cs.BATCH: ["b0"] * n,
        }
    )
    return anndata.AnnData(X=X, obs=obs)


def test_compute_mean_control_is_cached_within_a_run():
    reset_metric_caches()
    compute_mean_control(_tiny_adata(5, 1.0), "AAA")
    first = CELL_TYPE_MEAN_CONTROL["AAA"][0].to_numpy().copy()

    # Same cell type, different data: the cache is meant to short-circuit here,
    # which is exactly why it has to be cleared between runs.
    compute_mean_control(_tiny_adata(5, 9.0), "AAA")
    np.testing.assert_allclose(CELL_TYPE_MEAN_CONTROL["AAA"][0].to_numpy(), first)


def test_reset_metric_caches_lets_a_second_dataset_through():
    reset_metric_caches()
    compute_mean_control(_tiny_adata(5, 1.0), "AAA")
    np.testing.assert_allclose(
        CELL_TYPE_MEAN_CONTROL["AAA"][0].to_numpy(), np.full(5, 1.0)
    )

    reset_metric_caches()
    assert not CELL_TYPE_MEAN_CONTROL and not PERT_MEANS

    # A different gene count would have broadcast badly against the stale entry.
    compute_mean_control(_tiny_adata(7, 9.0), "AAA")
    np.testing.assert_allclose(
        CELL_TYPE_MEAN_CONTROL["AAA"][0].to_numpy(), np.full(7, 9.0)
    )


def test_train_resets_the_caches():
    """``main.train`` must clear the caches, not just offer a way to."""
    import inspect

    import main

    src = inspect.getsource(main.train)
    assert "reset_metric_caches()" in src
