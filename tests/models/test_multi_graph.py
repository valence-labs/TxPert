"""Unit tests for MultiGraph model."""

import torch
import torch.nn as nn

from gspp.models.pert_models.multi_graph import MultiGraph


class TestMultiGraph:
    """Test suite for MultiGraph model."""

    def test_multigraph_initialization(self, synthetic_graph_dict, device):
        """Test that MultiGraph can be initialized with basic parameters."""
        # Create a minimal GSPGraph object
        edge_index, edge_weight, pert2id = synthetic_graph_dict["go"]

        class MockGSPGraph:
            def __init__(self, graph_dict):
                self.graph_dict = graph_dict

        graph = MockGSPGraph(synthetic_graph_dict)

        # Minimal args required for MultiGraph (no_struct=True to avoid complex setup)
        args = {
            "no_struct": True,
            "phi_dim": 32,  # Required even with no_struct
            "input_dim": 16,
            "hidden_dim": 32,
            "output_dim": 16,
            "num_hidden": 2,
            "n_heads": 4,
            "activation": "relu",
        }

        model = MultiGraph(graph=graph, dropout=0.1, device=device, **args)

        assert isinstance(model, nn.Module)
        assert model.n_layers == len(synthetic_graph_dict)

    def test_multigraph_forward_pass(self, synthetic_graph_dict, device):
        """Test that MultiGraph forward pass produces correct output shape."""

        # Create a minimal GSPGraph object
        class MockGSPGraph:
            def __init__(self, graph_dict):
                self.graph_dict = graph_dict

        graph = MockGSPGraph(synthetic_graph_dict)

        # Args for MultiGraph with structural component
        # Note: node_dim and phi_dim must be equal (per historical configs)
        args = {
            "no_struct": False,
            "psi": 16,
            "edge_dim": 8,
            "node_dim": 32,  # Must equal phi_dim for historical correctness
            "phi_dim": 32,
            "attn_dropout": 0.0,
            "f_dropout": 0.0,  # Required for structural component
            "n_heads": 4,
            "input_dim": 16,
            "hidden_dim": 32,
            "output_dim": 16,
            "num_hidden": 2,
            "activation": "relu",
        }

        model = MultiGraph(graph=graph, dropout=0.0, device=device, **args)

        model = model.to(device)

        # Forward pass - MultiGraph expects list of graphs, p, and g_supra
        graphs_list = [
            (ei.to(device), ew.to(device), len(p2id))
            for ei, ew, p2id in synthetic_graph_dict.values()
        ]

        # Create p: list of layer indices for cross-layer attention
        num_layers = len(graphs_list)
        p = [[j for j in range(num_layers) if j != i] for i in range(num_layers)]

        # Create supra-adjacency matrix
        edges_list = []
        weights_list = []
        offset = 0
        for edge_index, edge_weight, num_nodes in graphs_list:
            new_edge_index = edge_index.clone()
            new_edge_index += offset
            edges_list.append(new_edge_index)
            weights_list.append(edge_weight)
            offset += num_nodes

        supra_edge_index = torch.cat(edges_list, dim=1)
        supra_edge_weight = torch.cat(weights_list)
        total_nodes = sum(g[2] for g in graphs_list)
        g_supra = (supra_edge_index, supra_edge_weight, total_nodes)

        output = model(graphs_list, p, g_supra)

        # Check output is a tensor (returns layer 0 representation)
        assert isinstance(output, torch.Tensor)
        assert not torch.isnan(output).any()
        # Output should be for the first layer's nodes
        expected_num_nodes = graphs_list[0][2]
        assert output.shape[0] == expected_num_nodes
        assert output.shape[1] == args["output_dim"]
