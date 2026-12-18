"""Unit tests for NodeFeatMLP model."""

import torch
import torch.nn as nn

from gspp.models.pert_models.node_feat_mlp import NodeFeatMLP


class TestNodeFeatMLP:
    """Test suite for NodeFeatMLP model."""

    def test_nodefeatmlp_initialization(self, synthetic_gsp_graph, device):
        """Test that NodeFeatMLP can be initialized with basic parameters."""
        num_nodes = len(synthetic_gsp_graph.pert2id)

        model = NodeFeatMLP(
            graph=synthetic_gsp_graph,
            hidden_dim=32,
            out_dim=16,
            node_feat_name="learnable",
            device=device,
        )

        assert isinstance(model, nn.Module)
        assert model.num_perts == num_nodes

    def test_nodefeatmlp_forward_pass(self, synthetic_gsp_graph, device):
        """Test that NodeFeatMLP forward pass produces correct output shape."""
        num_nodes = len(synthetic_gsp_graph.pert2id)

        hidden_dim = 32
        out_dim = 16

        model = NodeFeatMLP(
            graph=synthetic_gsp_graph,
            hidden_dim=hidden_dim,
            out_dim=out_dim,
            node_feat_name="learnable",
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
