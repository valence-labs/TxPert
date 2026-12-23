"""Tests for the generic-path gene-symbol coverage check."""

import warnings

import pytest

from gspp.data.coverage import check_pert_graph_coverage
from gspp.constants import CONTROL_LABEL

GRAPH = {f"GENE{i}" for i in range(100)}


def test_full_coverage_no_warning():
    perts = [f"GENE{i}" for i in range(50)] + [CONTROL_LABEL]
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning fails the test
        frac = check_pert_graph_coverage(perts, GRAPH)
    assert frac == 1.0


def test_partial_coverage_warns():
    # 6/10 matched -> 60% -> above warn threshold (0.5) -> no warn
    perts = [f"GENE{i}" for i in range(6)] + [f"NOPE{i}" for i in range(4)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        frac = check_pert_graph_coverage(perts, GRAPH)
    assert frac == 0.6

    # 3/10 matched -> 30% -> warn (5-50%)
    perts = [f"GENE{i}" for i in range(3)] + [f"NOPE{i}" for i in range(7)]
    with pytest.warns(UserWarning, match="Low graph coverage"):
        frac = check_pert_graph_coverage(perts, GRAPH)
    assert abs(frac - 0.3) < 1e-9


def test_no_coverage_raises():
    perts = [f"NOPE{i}" for i in range(20)]
    with pytest.raises(ValueError, match="barely match the knowledge graph"):
        check_pert_graph_coverage(perts, GRAPH)


def test_control_ignored():
    frac = check_pert_graph_coverage([CONTROL_LABEL, "GENE0"], GRAPH)
    assert frac == 1.0
