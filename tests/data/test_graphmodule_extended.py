"""Extended unit tests for graphmodule."""

import pytest
import torch
import pandas as pd
import tempfile
from pathlib import Path

from gspp.data.graphmodule import GSPGraph


class TestGSPGraphConstruction:
    """Test suite for GSPGraph construction."""

    @pytest.fixture
    def temp_graph_dir(self):
        """Create temporary directory for graph data. Returns base dir; GSPGraph adds /graphs subdirectory."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            # GSPGraph automatically adds /graphs subdirectory, so we return the base temp dir
            cache_dir = Path(tmp_dir)
            # Create the graphs subdirectory where the fixtures will place data
            graphs_dir = cache_dir / "graphs"
            graphs_dir.mkdir(parents=True)
            yield cache_dir

    @pytest.fixture
    def sample_string_graph(self, synthetic_pert2id, temp_graph_dir):
        """Create sample GO graph data."""
        graphs_dir = temp_graph_dir / "graphs"
        string_dir = graphs_dir / "string"
        string_dir.mkdir(parents=True)

        # Create sample GO edges
        go_df = pd.DataFrame(
            {
                "regulator": ["GENE1", "GENE2", "GENE3", "GENE4"],
                "target": ["GENE2", "GENE3", "GENE4", "GENE5"],
                "weight": [0.8, 0.7, 0.9, 0.6],
            }
        )

        graph_file = string_dir / "v11.5.parquet"
        go_df.to_parquet(graph_file, index=False)

        return temp_graph_dir

    def test_gsp_graph_builds_from_fixture(self, synthetic_pert2id, sample_string_graph):
        """GSPGraph builds a built-in graph from an edge list on disk."""
        graph = GSPGraph(
            pert2id=synthetic_pert2id,
            graph_cfg="string",
            cache_dir=str(sample_string_graph),
        )

        assert "string" in graph.graph_dict

        edge_index, edge_weight, pert2id_from_graph = graph.graph_dict["string"]
        num_nodes = len(pert2id_from_graph)

        assert isinstance(edge_index, torch.Tensor)
        assert isinstance(edge_weight, torch.Tensor)
        assert edge_index.shape[0] == 2
        assert edge_weight.size(0) == edge_index.shape[1]
        assert num_nodes == len(synthetic_pert2id)

    def test_gsp_graph_string_construction(self, synthetic_pert2id, temp_graph_dir):
        """Test GSPGraph with STRING graph type."""
        # Create STRING parquet file (same structure as GO, just different format)
        graphs_dir = temp_graph_dir / "graphs"
        string_dir = graphs_dir / "string"
        string_dir.mkdir(parents=True)

        # Create sample STRING edges (parquet format)
        string_df = pd.DataFrame(
            {
                "regulator": ["GENE1", "GENE2", "GENE3", "GENE4"],
                "target": ["GENE2", "GENE3", "GENE4", "GENE5"],
                "weight": [999, 800, 900, 700],  # STRING uses integer scores
            }
        )

        string_file = string_dir / "v11.5.parquet"
        string_df.to_parquet(string_file, index=False)

        graph = GSPGraph(
            pert2id=synthetic_pert2id,
            graph_cfg="string",
            cache_dir=str(temp_graph_dir),
        )

        assert "string" in graph.graph_dict

        edge_index, edge_weight, pert2id_from_graph = graph.graph_dict["string"]
        num_nodes = len(pert2id_from_graph)

        assert isinstance(edge_index, torch.Tensor)
        assert isinstance(edge_weight, torch.Tensor)
        assert num_nodes == len(synthetic_pert2id)

    def test_gsp_graph_multiple_types(self, synthetic_pert2id, temp_graph_dir):
        """Test GSPGraph with multiple graph types."""
        # Create two GO graphs with different settings
        graphs_dir = temp_graph_dir / "graphs"
        string_dir = graphs_dir / "string"
        string_dir.mkdir(parents=True)
        go_df = pd.DataFrame(
            {
                "regulator": ["GENE1", "GENE2", "GENE3"],
                "target": ["GENE2", "GENE3", "GENE4"],
                "weight": [0.8, 0.7, 0.9],
            }
        )
        go_df.to_parquet(string_dir / "v11.5.parquet", index=False)

        # Create graph with multiple GO graphs
        graph_cfg = {
            "graph0": {"graph_type": "string", "norm_weights": False},
            "graph1": {"graph_type": "string", "norm_weights": True},
        }

        graph = GSPGraph(
            pert2id=synthetic_pert2id,
            graph_cfg=graph_cfg,
            cache_dir=str(temp_graph_dir),
        )

        assert "graph0" in graph.graph_dict
        assert "graph1" in graph.graph_dict
        assert len(graph.graph_dict) == 2

    def test_gsp_graph_reduce2perts(self, temp_graph_dir):
        """Test GSPGraph with reduce2perts option."""
        # pert2id only contains subset of genes
        pert2id = {"GENE1": 0, "GENE2": 1, "GENE3": 2}

        graphs_dir = temp_graph_dir / "graphs"
        string_dir = graphs_dir / "string"
        string_dir.mkdir(parents=True)
        go_df = pd.DataFrame(
            {
                "regulator": ["GENE1", "GENE2", "GENE4"],  # GENE4 not in pert2id
                "target": ["GENE2", "GENE3", "GENE5"],  # GENE5 not in pert2id
                "weight": [0.8, 0.7, 0.9],
            }
        )
        go_df.to_parquet(string_dir / "v11.5.parquet", index=False)

        # With reduce2perts=True (default), should only include pert genes
        graph_cfg = {"graph0": {"graph_type": "string", "reduce2perts": True}}

        graph = GSPGraph(
            pert2id=pert2id,
            graph_cfg=graph_cfg,
            cache_dir=str(temp_graph_dir),
        )

        edge_index, edge_weight, pert2id_from_graph = graph.graph_dict["graph0"]
        num_nodes = len(pert2id_from_graph)

        # Should have num_nodes equal to pert2id size (only perturbation genes)
        assert num_nodes == len(pert2id)

    def test_gsp_graph_norm_weights(self, synthetic_pert2id, sample_string_graph):
        """Test GSPGraph with weight normalization."""
        # Test with norm_weights=True
        graph_cfg = {"graph0": {"graph_type": "string", "norm_weights": True}}

        graph = GSPGraph(
            pert2id=synthetic_pert2id,
            graph_cfg=graph_cfg,
            cache_dir=str(sample_string_graph),
        )

        edge_index, edge_weight, pert2id_from_graph = graph.graph_dict["graph0"]
        num_nodes = len(pert2id_from_graph)

        # Normalized weights should be in [0, 1] range
        assert (edge_weight >= 0).all()
        assert (edge_weight <= 1).all()

    def test_gsp_graph_empty_edges(self, temp_graph_dir):
        """Test GSPGraph handles empty edge case."""
        pert2id = {"GENE1": 0, "GENE2": 1, "GENE3": 2}

        graphs_dir = temp_graph_dir / "graphs"
        string_dir = graphs_dir / "string"
        string_dir.mkdir(parents=True)

        # Create GO graph with edges that won't match any genes
        # (edges between genes not in pert2id)
        go_df = pd.DataFrame(
            {
                "regulator": ["GENE_OTHER1", "GENE_OTHER2"],
                "target": ["GENE_OTHER3", "GENE_OTHER4"],
                "weight": [0.8, 0.7],
            }
        )
        go_df.to_parquet(string_dir / "v11.5.parquet", index=False)

        # This should create a graph with nodes but minimal/no edges
        graph = GSPGraph(
            pert2id=pert2id,
            graph_cfg="string",
            cache_dir=str(temp_graph_dir),
        )

        edge_index, edge_weight, pert2id_from_graph = graph.graph_dict["string"]
        num_nodes = len(pert2id_from_graph)

        # Should still have nodes
        assert num_nodes == len(pert2id)
        # May have 0 edges since none of the graph genes match
        assert edge_index.shape[0] == 2  # Still 2 rows (source, target)

    def test_gsp_graph_mode_top_k(self, synthetic_pert2id, sample_string_graph):
        """Test GSPGraph with top_k mode."""
        graph_cfg = {"graph0": {"graph_type": "string", "mode": "top_5"}}

        graph = GSPGraph(
            pert2id=synthetic_pert2id,
            graph_cfg=graph_cfg,
            cache_dir=str(sample_string_graph),
        )

        edge_index, edge_weight, pert2id_from_graph = graph.graph_dict["graph0"]
        num_nodes = len(pert2id_from_graph)

        # With top_5, each node should have at most 5 outgoing edges
        # (though our sample data may have fewer)
        assert edge_index.shape[1] <= num_nodes * 5

    def test_gsp_graph_caching(self, synthetic_pert2id, sample_string_graph):
        """Test that GSPGraph caches graph data."""
        # Create graph first time
        graph1 = GSPGraph(
            pert2id=synthetic_pert2id,
            graph_cfg="string",
            cache_dir=str(sample_string_graph),
        )

        # Create graph second time (should load from cache)
        graph2 = GSPGraph(
            pert2id=synthetic_pert2id,
            graph_cfg="string",
            cache_dir=str(sample_string_graph),
        )

        # Both should have identical graph data
        edge_index1, edge_weight1, num_nodes1 = graph1.graph_dict["string"]
        edge_index2, edge_weight2, num_nodes2 = graph2.graph_dict["string"]

        assert num_nodes1 == num_nodes2
        assert torch.equal(edge_index1, edge_index2)
        assert torch.equal(edge_weight1, edge_weight2)

    def test_gsp_graph_invalid_type(self, synthetic_pert2id, temp_graph_dir):
        """Test GSPGraph with invalid graph type."""
        with pytest.raises((ValueError, KeyError, FileNotFoundError)):
            graph = GSPGraph(
                pert2id=synthetic_pert2id,
                graph_cfg="invalid_graph_type",
                cache_dir=str(temp_graph_dir),
            )
