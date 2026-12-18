import pytest
import torch
import numpy as np
from gspp.models.pert_models.basic_gnn import GNN


class MockGSPGraph:
    """Mock GSPGraph for testing."""

    def __init__(self, edge_index, edge_weight, pert2id):
        self.graph_dict = {"main": (edge_index, edge_weight, pert2id)}
        self.pert2id = pert2id
        self.node_feat = None


@pytest.fixture
def dummy_graph_tuple():
    # Create a dummy dense graph structure.
    pert2id = {"pert1": 0, "pert2": 1, "pert3": 2}
    num_nodes = len(pert2id)
    # Create a dense edge index similar to GSPGraph "dense" mode.
    indices = torch.combinations(torch.arange(num_nodes), r=2).t()
    indices = torch.cat([indices, indices.flip(0)], dim=1)
    edge_index = indices
    edge_weight = torch.ones(edge_index.size(1), dtype=torch.float)

    # Return MockGSPGraph instead of tuple
    return MockGSPGraph(edge_index, edge_weight, pert2id)


@pytest.fixture
def dummy_node_feat_dict(dummy_graph_tuple):
    # Create dummy precomputed features for each perturbation.
    pert2id = dummy_graph_tuple.pert2id
    d = 64  # dummy embedding dimension
    feat = {}
    arr_dict = {}
    for p in pert2id.keys():
        arr_dict[p] = np.ones(d, dtype=np.float32)
    feat["random"] = arr_dict
    return feat


@pytest.mark.parametrize("skip", ["none"])
@pytest.mark.parametrize("dropout", [0.0, 0.5])
@pytest.mark.parametrize("frozen_embeddings", [True, False])
def test_gnn_forward(dummy_graph_tuple, skip, dropout, frozen_embeddings):
    in_dim = 64
    hidden_dim = 64
    out_dim = 64

    # Note: node_feat_dict parameter was removed in Phase 3 merge
    # Node features now come from GSPGraph.node_feat attribute
    model = GNN(
        in_dim=in_dim,
        graph=dummy_graph_tuple,
        layer_type="gat_v2",
        num_layers=2,
        skip=skip,
        hidden_dim=hidden_dim,
        out_dim=out_dim,
        dropout=dropout,
        num_heads=2,
        concat=False,
        add_self_loops=False,
        use_edge_weight=False,
        device="cpu",
        frozen_embeddings=frozen_embeddings,
    )
    # Use the edge_index and edge_weight from the dummy graph.
    edge_index, edge_weight, _ = dummy_graph_tuple.graph_dict["main"]
    out = model(edge_index, edge_weight)
    # The output should have shape (number of perturbations, out_dim)
    assert out.shape == (len(dummy_graph_tuple.pert2id), out_dim)


@pytest.mark.parametrize("frozen_embeddings", [True, False])
def test_gnn_embedding_grad(dummy_graph_tuple, frozen_embeddings):
    """Test that frozen_embeddings parameter is respected for learned embeddings."""
    model = GNN(
        in_dim=32,
        graph=dummy_graph_tuple,
        layer_type="gat_v2",
        num_layers=1,
        skip="none",
        hidden_dim=64,
        out_dim=64,
        dropout=0.0,
        num_heads=2,
        concat=False,
        add_self_loops=False,
        use_edge_weight=False,
        device="cpu",
        frozen_embeddings=frozen_embeddings,
    )
    # Check that the embedding parameters are frozen or not according to the flag.
    for param in model.pert_embeddings.parameters():
        assert param.requires_grad == (not frozen_embeddings)
