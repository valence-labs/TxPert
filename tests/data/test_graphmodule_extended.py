"""Unit tests for graphmodule."""

import logging

import pytest
import torch
import numpy as np
import pandas as pd
import tempfile
from pathlib import Path

from gspp.data.datamodule import _get_id2pert
from gspp.data.graphmodule import GSPGraph, FEATURES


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

    def test_gsp_graph_builds_from_fixture(
        self, synthetic_pert2id, sample_string_graph
    ):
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
            GSPGraph(
                pert2id=synthetic_pert2id,
                graph_cfg="invalid_graph_type",
                cache_dir=str(temp_graph_dir),
            )


@pytest.fixture(params=list(FEATURES))
def feat_type(request):
    """One built-in node-feature type per parametrization."""
    return request.param


@pytest.fixture
def dense_graph():
    """A dense GSPGraph over three perturbations, built without any files."""
    return GSPGraph(
        pert2id={"BRCA1": 1, "TP53": 2, "CFTR": 3},
        feat_types=list(FEATURES),
        graph_cfg="dense",
    )


class TestGSPGraphFeaturesAndDownsampling:
    """Node features, downsampling and the perturbation union.

    These came from gspp/data/tests/graphmodule_test.py, which pyproject's
    testpaths never collected. The construction tests that overlapped
    TestGSPGraphConstruction above are not carried over; what is left is the
    behaviour nothing else covers.
    """

    def test_create_graph_dense(self, dense_graph):
        """create_graph returns (edge_index, edge_weight, pert2id)."""
        edge_index, edge_weight, pert2id = dense_graph.create_graph("dense")

        assert isinstance(edge_index, torch.Tensor)
        assert isinstance(edge_weight, torch.Tensor)
        assert pert2id == dense_graph.pert2id
        assert edge_index.shape[0] == 2
        assert edge_weight.shape[0] == edge_index.shape[1]

    def test_downsample_graph(self, dense_graph):
        """p_downsample keeps that fraction of the edges, weights included."""
        edge_index = torch.tensor([[0, 1, 2], [1, 2, 0]])
        edge_weight = torch.tensor([0.1, 0.2, 0.3])

        kept_index, kept_weight, _ = dense_graph.downsample_graph(
            (edge_index, edge_weight, dense_graph.pert2id),
            p_downsample=0.5,
            seed_downsample=42,
        )

        assert kept_index.shape[1] == 1
        assert kept_weight.shape[0] == 1
        # The surviving edge is one of the originals, not a new one.
        assert kept_index[:, 0].tolist() in edge_index.t().tolist()

    def test_create_node_feat(self, dense_graph, feat_type):
        """Every built-in feature type yields one array per perturbation."""
        node_feat = dense_graph.create_node_feat(feat_type)

        assert set(node_feat) == set(dense_graph.pert2id)
        assert all(isinstance(v, np.ndarray) for v in node_feat.values())
        widths = {v.shape[-1] for v in node_feat.values()}
        assert len(widths) == 1, "all perturbations must share one feature width"

    def test_invalid_node_feat(self, dense_graph):
        """An unknown feature type is rejected rather than silently skipped."""
        with pytest.raises(ValueError):
            dense_graph.create_node_feat("invalid_type")

    def test_all_perts_is_the_union_over_graphs(self, dense_graph):
        """all_perts collects the perturbations of every configured graph."""
        union = set()
        for _, _, pert_ids in dense_graph.graph_dict.values():
            union |= set(pert_ids)

        assert set(dense_graph.all_perts) == union

    def test_gene_coverage(self, feat_type):
        """The built-in embeddings must cover some of the GEARS gene set."""
        source_genes = set(_get_id2pert().values())
        embeddings = FEATURES[feat_type]()
        target_genes = set(embeddings.index.get_level_values("gene_name"))

        common = source_genes & target_genes
        logging.info("%d of %d source genes covered", len(common), len(source_genes))
        assert common


def _downsampled_edges(seed_downsample, random_seed):
    """Build a downsampled dense graph and return its edge index."""
    graph = GSPGraph(
        pert2id={f"g{i}": i for i in range(12)},
        feat_types=["random"],
        graph_cfg={
            "graph0": {
                "graph_type": "dense",
                "p_downsample": 0.5,
                "seed_downsample": seed_downsample,
                "random_seed": random_seed,
            }
        },
    )
    return graph.graph_dict["graph0"][0]


def test_configured_seed_downsample_is_the_seed_that_is_used():
    """A configured seed_downsample must drive the downsample, not random_seed.

    The constructor popped seed_downsample out of graph_args and then called
    downsample_graph with random_seed in that positional slot, so the setting
    was read and discarded. Both configs that ship it happen to set 42, the
    same value random_seed defaults to, which is why nothing ever noticed.
    """
    # Same seed_downsample, different random_seed -> same edges.
    a = _downsampled_edges(seed_downsample=7, random_seed=1)
    b = _downsampled_edges(seed_downsample=7, random_seed=999)
    assert torch.equal(a, b), "random_seed must not affect the downsample"

    # Different seed_downsample -> a different draw.
    c = _downsampled_edges(seed_downsample=123, random_seed=1)
    assert not torch.equal(a, c), "seed_downsample must affect the downsample"

    # Unset seed_downsample still falls back to random_seed, so existing
    # configs that only set random_seed keep reproducing.
    d = _downsampled_edges(seed_downsample=None, random_seed=7)
    assert torch.equal(a, d)
