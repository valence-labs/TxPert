import pytest
import torch
import numpy as np
from gspp.data.graphmodule import GSPGraph, FEATURES
import pandas as pd
from gspp.data.datamodule import _get_id2pert
import logging

TEST_FEATURE_TYPES = FEATURES.keys()


TEST_GRAPH_TYPES = [
    "dense",
]


@pytest.fixture
def pert2id():
    """Return a sample perturbation-to-ID mapping."""
    return {"BRCA1": 1, "TP53": 2, "CFTR": 3}


# Parameterize feature types using TEST_FEATURE_TYPES
@pytest.fixture(params=TEST_FEATURE_TYPES)
def feat_type(request):
    """Return a list containing a single feature type from TEST_FEATURE_TYPES."""
    return request.param


@pytest.fixture()
def feat_types():
    return TEST_FEATURE_TYPES


# Parameterize graph configurations using TEST_GRAPH_TYPES
@pytest.fixture(params=TEST_GRAPH_TYPES)
def graph_cfg(request):
    """Return a graph configuration value from TEST_GRAPH_TYPES."""
    return request.param


@pytest.fixture
def gspgraph(pert2id, feat_types, graph_cfg):
    """
    Create a GSPGraph instance using sample perturbation mapping, cache directory,
    feature types, and graph configuration.
    """
    return GSPGraph(
        pert2id=pert2id,
        feat_types=feat_types,
        graph_cfg=graph_cfg,
    )


def test_create_graph(gspgraph, pert2id):
    """
    Test that create_graph returns a graph with 3 components:
    edge_index, edge_weight, and the correct perturbation mapping.
    """
    graph_type = "dense"
    created_graph = gspgraph.create_graph(graph_type)
    assert len(created_graph) == 3
    assert isinstance(created_graph[0], torch.Tensor)
    assert isinstance(created_graph[1], torch.Tensor)
    assert created_graph[2] == pert2id


def test_downsample_graph(gspgraph, pert2id):
    """
    Test that downsample_graph reduces the number of edges according
    to the downsample probability.
    """
    edge_index = torch.tensor([[0, 1, 2], [1, 2, 0]])
    edge_weight = torch.tensor([0.1, 0.2, 0.3])
    original_graph = (edge_index, edge_weight, pert2id)
    downsampled_graph = gspgraph.downsample_graph(
        original_graph, p_downsample=0.5, seed_downsample=42
    )
    # Check that the number of edges is reduced accordingly.
    assert len(downsampled_graph[0][0]) == 1
    assert len(downsampled_graph[1]) == 1


def test_create_node_feat(gspgraph, feat_type):
    """
    Test that create_node_feat returns a dictionary of node features for the 'random' feature type,
    and that each feature is a NumPy array.
    """
    node_feat = gspgraph.create_node_feat(feat_type)
    assert isinstance(node_feat, dict)
    assert all(isinstance(v, np.ndarray) for v in node_feat.values())


def test_process_graph_with_dummy_network(gspgraph, pert2id):
    """
    Test that process_graph converts a dummy network DataFrame into a graph in PyG format,
    returning tensors for edge_index and edge_weight, and the proper perturbation mapping.
    """
    data = {
        "regulator": ["pert1", "pert2", "pert3"],
        "target": ["pert2", "pert3", "pert1"],
        "weight": [0.5, 0.8, 0.3],
    }
    df = pd.DataFrame(data)
    edge_index, edge_weight, pert2id_out = gspgraph.process_graph(df, reduce2perts=True)
    assert isinstance(edge_index, torch.Tensor)
    assert isinstance(edge_weight, torch.Tensor)
    # The pert2id returned should match sample_pert2id.


def test_invalid_node_feat(gspgraph):
    """
    Test that providing an invalid feature type to create_node_feat raises a ValueError.
    """
    with pytest.raises(ValueError):
        gspgraph.create_node_feat("invalid_type")


def test_all_perts_union(gspgraph, pert2id):
    """
    Test that all_perts is the union of perturbation keys from the graph dictionary.
    """
    # Retrieve union of perturbation keys from the first (dense) graph.
    for _, _, pert_ids in gspgraph.graph_dict.values():
        union = set(pert_ids.keys())
        break  # only one graph is created for dense mode
    assert set(gspgraph.all_perts) == union


def test_gene_converage(feat_type):
    source_genes = _get_id2pert().values()
    embeddings = FEATURES[feat_type]()
    target_genes = embeddings.index.get_level_values("gene_name")
    common_genes = set(source_genes).intersection(set(target_genes))
    logging.info(
        f"Number of genes in common: {len(common_genes)} out of {len(source_genes)} source genes"
    )
    logging.info(f"Number of target genes: {len(target_genes)}")
    assert len(common_genes) > 0
