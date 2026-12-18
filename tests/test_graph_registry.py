"""Tests for graph registry system."""

import pytest
import torch
from gspp.registry import graph_registry
from gspp.data.graphmodule import GSPGraph


def test_graph_registry_basic():
    """Test basic graph registry operations."""

    # Define a simple custom loader
    def custom_loader(graph_args=None):
        edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
        edge_weight = torch.tensor([1.0, 1.0], dtype=torch.float)
        pert2id = {"gene1": 0, "gene2": 1}
        return edge_index, edge_weight, pert2id

    # Register custom graph
    graph_registry.register("test_custom", custom_loader)

    # Check registration
    assert graph_registry.is_registered("test_custom")
    assert "test_custom" in graph_registry.get_all_types()

    # Get loader
    loader = graph_registry.get("test_custom")
    assert loader is not None

    # Load graph
    edge_index, edge_weight, pert2id = loader()
    assert edge_index.shape == (2, 2)
    assert edge_weight.shape == (2,)
    assert len(pert2id) == 2

    # Cleanup
    graph_registry.unregister("test_custom")
    assert not graph_registry.is_registered("test_custom")


def test_custom_graphs_via_config():
    """Test ad-hoc custom graph registration via config parameter."""
    # Create a minimal test CSV
    import tempfile
    import os

    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        f.write("regulator,target,weight\n")
        f.write("gene1,gene2,0.9\n")
        f.write("gene2,gene1,0.8\n")
        csv_path = f.name

    try:
        # Define pert2id
        pert2id = {"gene1": 0, "gene2": 1}

        # Create graph module with custom graph
        custom_graphs = {
            "test_csv_graph": {
                "format": "csv",
                "path": csv_path,
                "reduce2perts": True,
            }
        }

        gm = GSPGraph(
            pert2id=pert2id,
            graph_cfg={"graph1": {"graph_type": "test_csv_graph"}},
            custom_graphs=custom_graphs,
        )

        # Check that graph was created
        assert "graph1" in gm.graph_dict
        edge_index, edge_weight, result_pert2id = gm.graph_dict["graph1"]

        # Verify graph structure
        assert edge_index.shape[0] == 2  # (2, num_edges)
        assert edge_weight.shape[0] == edge_index.shape[1]
        assert result_pert2id == pert2id

    finally:
        # Cleanup
        os.unlink(csv_path)
        graph_registry.unregister("test_csv_graph")


def test_mix_custom_and_builtin_graphs():
    """Test using both custom and built-in graph types together."""
    import tempfile
    import os

    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        f.write("regulator,target,weight\n")
        f.write("gene1,gene2,0.9\n")
        csv_path = f.name

    try:
        pert2id = {"gene1": 0, "gene2": 1}

        custom_graphs = {
            "my_custom": {"format": "csv", "path": csv_path, "reduce2perts": True}
        }

        # Mix custom and dense (built-in)
        gm = GSPGraph(
            pert2id=pert2id,
            graph_cfg={
                "custom_graph": {"graph_type": "my_custom"},
                "dense_graph": {"graph_type": "dense"},
            },
            custom_graphs=custom_graphs,
        )

        # Both graphs should be present
        assert "custom_graph" in gm.graph_dict
        assert "dense_graph" in gm.graph_dict

    finally:
        os.unlink(csv_path)
        graph_registry.unregister("my_custom")


def test_invalid_graph_type_error():
    """Test that requesting an invalid graph type gives a helpful error."""
    pert2id = {"gene1": 0, "gene2": 1}

    with pytest.raises(ValueError, match="Graph type 'nonexistent' not found"):
        gm = GSPGraph(
            pert2id=pert2id, graph_cfg={"graph1": {"graph_type": "nonexistent"}}
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_shipped_graphs_fall_back_to_the_repo_copy(tmp_path, monkeypatch):
    """A graph that ships in data/graphs/ must survive GSP_BASE_PATH elsewhere.

    graph.cache_dir defaults to GSP_BASE_PATH, so without a fallback a user who
    points GSP_BASE_PATH at their own data directory silently loses STRING.
    """
    from gspp.data.graphmodule import GSPGraph

    g = GSPGraph.__new__(GSPGraph)
    g.cache_dir = str(tmp_path)  # empty: nothing is there
    for graph_type in ("string", "go_top_50"):
        df = g._load_network_df(graph_type)
        assert df is not None and len(df) > 0, f"{graph_type} did not fall back"
