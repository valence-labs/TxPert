"""Edge-selection modes parse the same way wherever they are applied.

Small networks go through ``GSPGraph.process_graph``; networks too large to
hold at once go through ``_process_large_pickle`` chunk by chunk. The two had
drifted: one matched "cossim-threshold", the other "cossim_threshold", and
since both split the mode on an underscore to get its argument, the second
could never match -- cosine thresholding on a large pickle was unreachable.

Both also compared similarities against the raw percentage instead of the
fraction they had just computed from it, so the filter dropped every edge.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gspp.data.graphmodule import (
    ABS_MODES,
    CHUNKED_MODES,
    EDGE_MODES,
    GSPGraph,
    cossim_threshold,
    parse_edge_mode,
)


@pytest.mark.parametrize(
    "mode,expected",
    [
        (None, (None, None)),
        ("top_50", ("top", 50)),
        ("threshold_10", ("threshold", 10)),
        ("percentile_75", ("percentile", 75)),
        ("percentile-abs_75", ("percentile-abs", 75)),
        # Both spellings of the compound name land in the same place.
        ("cossim-threshold_90", ("cossim-threshold", 90)),
        ("cossim_threshold_90", ("cossim-threshold", 90)),
        ("cossim_threshold_abs_90", ("cossim-threshold-abs", 90)),
    ],
)
def test_parse_edge_mode(mode, expected):
    assert parse_edge_mode(mode) == expected


@pytest.mark.parametrize(
    "mode,match",
    [
        ("percentile", "no argument"),
        ("percentile_abc", "integer argument"),
        ("nonsense_10", "Unknown edge mode"),
    ],
)
def test_parse_edge_mode_rejects_junk(mode, match):
    with pytest.raises(ValueError, match=match):
        parse_edge_mode(mode)


def test_every_known_mode_round_trips():
    """EDGE_MODES is the list the error message promises; all of it must parse."""
    for name in EDGE_MODES:
        assert parse_edge_mode(f"{name}_50") == (name, 50)


def test_abs_is_accepted_only_where_it_is_implemented():
    """Only the modes with an absolute-value branch may carry "-abs".

    "top-abs" and "threshold-abs" match no filtering branch in either path, so
    accepting them would silently keep every edge -- the failure this whole
    change is about.
    """
    for name in ABS_MODES:
        assert parse_edge_mode(f"{name}-abs_50") == (f"{name}-abs", 50)

    for name in set(EDGE_MODES) - set(ABS_MODES):
        with pytest.raises(ValueError, match="no absolute-value variant"):
            parse_edge_mode(f"{name}-abs_50")
        with pytest.raises(ValueError, match="no absolute-value variant"):
            parse_edge_mode(f"{name}_abs_50")


def test_chunked_modes_are_the_ones_the_chunked_reader_implements():
    """A mode the chunked reader has no branch for must not pass silently."""
    assert set(CHUNKED_MODES) <= set(EDGE_MODES)
    assert "threshold" not in CHUNKED_MODES  # per target, needs the whole network


def test_cossim_threshold_scales_the_percentage():
    """The argument is a percentage; similarities are in [-1, 1]."""
    assert cossim_threshold(90) == pytest.approx(0.9)
    assert cossim_threshold(10) == pytest.approx(0.1)


def test_cossim_threshold_rejects_out_of_range():
    with pytest.raises(ValueError, match="between 0 and 100"):
        cossim_threshold(150)


def test_cossim_threshold_warns_when_very_low():
    with pytest.warns(UserWarning, match="very low"):
        assert cossim_threshold(5) == pytest.approx(0.05)


def _similarity_network():
    """Edges whose similarities straddle a 0.9 cut-off, with negatives."""
    return pd.DataFrame(
        {
            "gene1": ["A", "B", "C", "D", "E"],
            "gene2": ["T", "T", "T", "T", "T"],
            "similarity": [0.95, 0.92, 0.5, -0.97, 0.1],
        }
    )


def test_cossim_threshold_keeps_the_right_edges():
    """A 90% cut-off keeps similarities >= 0.9, not >= 90."""
    net = _similarity_network()
    threshold = cossim_threshold(90)
    kept = net[net["similarity"] >= threshold]
    assert set(kept["gene1"]) == {"A", "B"}
    # Comparing against the raw argument, as the code used to, keeps nothing.
    assert net[net["similarity"] >= 90].empty


def test_cossim_threshold_abs_includes_strong_negatives():
    net = _similarity_network()
    threshold = cossim_threshold(90)
    kept = net[net["similarity"].abs() >= threshold]
    assert set(kept["gene1"]) == {"A", "B", "D"}


class _GraphStub:
    """``process_graph`` only needs ``pert2id`` from its instance."""

    def __init__(self, genes):
        self.pert2id = {g: i for i, g in enumerate(genes)}

    process_graph = GSPGraph.process_graph


def test_process_graph_applies_a_cosine_threshold():
    """End to end: the mode reaches the filter and keeps the intended edges."""
    net = _similarity_network()
    stub = _GraphStub(["A", "B", "C", "D", "E", "T"])

    edge_index, edge_weight, _ = stub.process_graph(
        net.copy(), reduce2perts=True, mode="cossim-threshold_90"
    )
    assert sorted(np.round(edge_weight.numpy(), 2)) == [0.92, 0.95]

    # The underscore spelling is the one the large-pickle path used; it must
    # reach the same filter rather than falling through.
    same, same_w, _ = stub.process_graph(
        net.copy(), reduce2perts=True, mode="cossim_threshold_90"
    )
    assert sorted(np.round(same_w.numpy(), 2)) == [0.92, 0.95]


def test_process_graph_without_a_mode_keeps_every_edge():
    net = _similarity_network()
    stub = _GraphStub(["A", "B", "C", "D", "E", "T"])
    _, edge_weight, _ = stub.process_graph(net.copy(), reduce2perts=True, mode=None)
    assert len(edge_weight) == len(net)
