"""Unit tests for Node2Vec model."""

import torch
import torch.nn as nn

from gspp.models.pert_models.node2vec import Node2VecModel


class TestNode2Vec:
    """Test suite for Node2Vec model."""

    def test_node2vec_initialization(self, synthetic_gsp_graph, device):
        """Test that Node2Vec can be initialized with basic parameters."""
        num_nodes = len(synthetic_gsp_graph.pert2id)

        model = Node2VecModel(
            graph=synthetic_gsp_graph, hidden_dim=32, out_dim=16, device=device
        )

        assert isinstance(model, nn.Module)
        assert model.num_perts == num_nodes

    def test_node2vec_forward_pass(self, synthetic_gsp_graph, device):
        """Test that Node2Vec forward pass produces correct output shape."""
        num_nodes = len(synthetic_gsp_graph.pert2id)

        hidden_dim = 32
        out_dim = 16

        model = Node2VecModel(
            graph=synthetic_gsp_graph,
            hidden_dim=hidden_dim,
            out_dim=out_dim,
            walk_length=10,
            walks_per_node=5,
            device=device,
        )

        model = model.to(device)
        edge_index, edge_weight, _ = synthetic_gsp_graph.graph_dict["go"]
        edge_index = edge_index.to(device)
        edge_weight = edge_weight.to(device)

        # Forward pass
        output = model(edge_index, edge_weight)

        # Check output shape
        assert output.shape == (num_nodes, out_dim)
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()
