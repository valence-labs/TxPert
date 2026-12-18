"""Unit tests for SimpleAdjacencyMapModel."""

import torch
import torch.nn as nn

from gspp.models.pert_models.simple_adjacency_map import SimpleAdjacencyMapModel


class TestSimpleAdjacencyMap:
    """Test suite for SimpleAdjacencyMapModel."""

    def test_adjacencymap_initialization(self, synthetic_gsp_graph, device):
        """Test that SimpleAdjacencyMapModel can be initialized with basic parameters."""
        model = SimpleAdjacencyMapModel(
            graph=synthetic_gsp_graph, hidden_dim=32, out_dim=16, device=device
        )

        assert isinstance(model, nn.Module)
        assert model.num_perts == len(synthetic_gsp_graph.pert2id)

    def test_adjacencymap_forward_pass(self, synthetic_gsp_graph, device):
        """Test that SimpleAdjacencyMapModel forward pass produces correct output shape."""
        num_nodes = len(synthetic_gsp_graph.pert2id)
        hidden_dim = 32
        out_dim = 16

        model = SimpleAdjacencyMapModel(
            graph=synthetic_gsp_graph,
            hidden_dim=hidden_dim,
            out_dim=out_dim,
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
