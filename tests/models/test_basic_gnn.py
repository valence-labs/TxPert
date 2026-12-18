"""Unit tests for basic GNN model."""

import pytest
import torch
import torch.nn as nn

from gspp.models.pert_models.basic_gnn import GNN


class TestBasicGNN:
    """Test suite for basic GNN model."""

    def test_gnn_initialization(self, synthetic_gsp_graph, device):
        """Test that GNN can be initialized with basic parameters."""
        num_nodes = len(synthetic_gsp_graph.pert2id)

        model = GNN(
            graph=synthetic_gsp_graph,
            layer_type="gat_v2",
            num_layers=2,
            hidden_dim=32,
            out_dim=32,
            device=device,
        )

        assert isinstance(model, nn.Module)
        assert model.num_perts == num_nodes
        assert model.num_layers == 2
        assert len(model.gnn_layers) == 2

    def test_gnn_forward_pass(self, synthetic_gsp_graph, device):
        """Test that GNN forward pass produces correct output shape."""
        num_nodes = len(synthetic_gsp_graph.pert2id)

        hidden_dim = 32
        out_dim = 16

        model = GNN(
            graph=synthetic_gsp_graph,
            layer_type="gat_v2",
            num_layers=2,
            hidden_dim=hidden_dim,
            out_dim=out_dim,
            dropout=0.0,  # No dropout for deterministic testing
            device=device,
        )

        # Move to device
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

    def test_gnn_with_edge_weights(self, synthetic_gsp_graph, device):
        """Test GNN with edge weight usage enabled."""
        num_nodes = len(synthetic_gsp_graph.pert2id)

        model = GNN(
            graph=synthetic_gsp_graph,
            layer_type="gat_v2",
            num_layers=2,
            hidden_dim=32,
            out_dim=16,
            use_edge_weight=True,
            device=device,
        )

        model = model.to(device)
        edge_index, edge_weight, _ = synthetic_gsp_graph.graph_dict["go"]
        edge_index = edge_index.to(device)
        edge_weight = edge_weight.to(device)

        output = model(edge_index, edge_weight)

        assert output.shape == (num_nodes, 16)
        assert not torch.isnan(output).any()

    def test_gnn_skip_connections(self, synthetic_gsp_graph, device):
        """Test GNN with different skip connection types."""
        num_nodes = len(synthetic_gsp_graph.pert2id)

        skip_types = ["none", "skip_cat", "skip_sum_learned", "skip_cat_learned"]

        for skip_type in skip_types:
            model = GNN(
                graph=synthetic_gsp_graph,
                layer_type="gat_v2",
                num_layers=2,
                hidden_dim=32,
                out_dim=16,
                skip=skip_type,
                device=device,
            )

            model = model.to(device)
            edge_index, edge_weight, _ = synthetic_gsp_graph.graph_dict["go"]
            edge_index = edge_index.to(device)
            edge_weight = edge_weight.to(device)

            output = model(edge_index, edge_weight)

            assert output.shape == (num_nodes, 16), f"Failed for skip type: {skip_type}"
            assert not torch.isnan(
                output
            ).any(), f"NaN detected for skip type: {skip_type}"

    def test_gnn_gradient_flow(self, synthetic_gsp_graph, device):
        """Test that gradients flow through the model correctly."""

        model = GNN(
            graph=synthetic_gsp_graph,
            layer_type="gat_v2",
            num_layers=2,
            hidden_dim=32,
            out_dim=16,
            device=device,
            # frozen_embeddings defaults to False, so gradients flow
        )

        model = model.to(device)
        edge_index, edge_weight, _ = synthetic_gsp_graph.graph_dict["go"]
        edge_index = edge_index.to(device)
        edge_weight = edge_weight.to(device)

        # Forward pass
        output = model(edge_index, edge_weight)

        # Compute dummy loss
        loss = output.sum()

        # Backward pass
        loss.backward()

        # Check that gradients exist for embedding layer
        assert model.pert_embeddings.weight.grad is not None
        assert not torch.isnan(model.pert_embeddings.weight.grad).any()

        # Check that gradients exist for output layer
        assert model.out_nn.weight.grad is not None
        assert not torch.isnan(model.out_nn.weight.grad).any()

    def test_gnn_different_layer_types(self, synthetic_gsp_graph, device):
        """Test GNN with different layer types."""
        num_nodes = len(synthetic_gsp_graph.pert2id)

        # Test with different GAT variants
        # Note: GCN support requires fixing edge_dim parameter passing in GNN model
        layer_types = ["gat_v2", "gat"]

        for layer_type in layer_types:
            model = GNN(
                graph=synthetic_gsp_graph,
                layer_type=layer_type,
                num_layers=2,
                hidden_dim=32,
                out_dim=16,
                use_edge_weight=False,
                device=device,
            )

            model = model.to(device)
            edge_index, edge_weight, _ = synthetic_gsp_graph.graph_dict["go"]
            edge_index_device = edge_index.to(device)
            edge_weight_device = edge_weight.to(device)

            output = model(edge_index_device, edge_weight_device)

            assert output.shape == (
                num_nodes,
                16,
            ), f"Failed for layer type: {layer_type}"
            assert not torch.isnan(output).any(), f"NaN for layer type: {layer_type}"

    def test_gnn_concat_mode(self, synthetic_gsp_graph, device):
        """Test GNN with multi-head concatenation."""
        num_nodes = len(synthetic_gsp_graph.pert2id)

        num_heads = 4
        hidden_dim = 16

        model = GNN(
            graph=synthetic_gsp_graph,
            layer_type="gat_v2",
            num_layers=2,
            hidden_dim=hidden_dim,
            out_dim=32,
            num_heads=num_heads,
            concat=True,
            device=device,
        )

        model = model.to(device)
        edge_index, edge_weight, _ = synthetic_gsp_graph.graph_dict["go"]
        edge_index = edge_index.to(device)
        edge_weight = edge_weight.to(device)

        output = model(edge_index, edge_weight)

        assert output.shape == (num_nodes, 32)
        assert not torch.isnan(output).any()

    def test_gnn_dropout(self, synthetic_gsp_graph, device):
        """Test GNN with dropout enabled."""

        model = GNN(
            graph=synthetic_gsp_graph,
            layer_type="gat_v2",
            num_layers=2,
            hidden_dim=32,
            out_dim=16,
            dropout=0.5,
            device=device,
        )

        model = model.to(device)
        edge_index, edge_weight, _ = synthetic_gsp_graph.graph_dict["go"]
        edge_index = edge_index.to(device)
        edge_weight = edge_weight.to(device)

        # Test in training mode (dropout active)
        model.train()
        output_train_1 = model(edge_index, edge_weight)
        output_train_2 = model(edge_index, edge_weight)

        # Outputs should be different due to dropout
        assert not torch.allclose(output_train_1, output_train_2)

        # Test in eval mode (dropout inactive)
        model.eval()
        with torch.no_grad():
            output_eval_1 = model(edge_index, edge_weight)
            output_eval_2 = model(edge_index, edge_weight)

        # Outputs should be identical in eval mode
        assert torch.allclose(output_eval_1, output_eval_2)

    def test_gnn_self_loops(self, synthetic_gsp_graph, device):
        """Test GNN with self-loops enabled."""
        num_nodes = len(synthetic_gsp_graph.pert2id)

        model = GNN(
            graph=synthetic_gsp_graph,
            layer_type="gat_v2",
            num_layers=2,
            hidden_dim=32,
            out_dim=16,
            add_self_loops=True,
            device=device,
        )

        model = model.to(device)
        edge_index, edge_weight, _ = synthetic_gsp_graph.graph_dict["go"]
        edge_index = edge_index.to(device)
        edge_weight = edge_weight.to(device)

        output = model(edge_index, edge_weight)

        assert output.shape == (num_nodes, 16)
        assert not torch.isnan(output).any()

    def test_gnn_varying_num_layers(self, synthetic_gsp_graph, device):
        """Test GNN with different numbers of layers."""
        num_nodes = len(synthetic_gsp_graph.pert2id)

        for num_layers in [1, 2, 4, 6]:
            model = GNN(
                graph=synthetic_gsp_graph,
                layer_type="gat_v2",
                num_layers=num_layers,
                hidden_dim=32,
                out_dim=16,
                device=device,
            )

            model = model.to(device)
            edge_index, edge_weight, _ = synthetic_gsp_graph.graph_dict["go"]
            edge_index = edge_index.to(device)
            edge_weight = edge_weight.to(device)

            output = model(edge_index, edge_weight)

            assert output.shape == (num_nodes, 16), f"Failed for {num_layers} layers"
            assert len(model.gnn_layers) == num_layers

    @pytest.mark.parametrize("frozen_embeddings", [True, False])
    def test_gnn_frozen_embeddings(
        self, synthetic_gsp_graph, device, frozen_embeddings
    ):
        """frozen_embeddings=True must stop the embeddings learning.

        From gspp/models/pert_models/tests/basic_gnn_test.py, which pyproject's
        testpaths never collected. Every other test here runs the default
        (False), so this flag had no coverage at all. The forward-pass and
        dropout cases in that file duplicated tests above and are not carried
        over.
        """
        model = GNN(
            graph=synthetic_gsp_graph,
            layer_type="gat_v2",
            num_layers=2,
            hidden_dim=32,
            out_dim=16,
            device=device,
            frozen_embeddings=frozen_embeddings,
        ).to(device)

        for param in model.pert_embeddings.parameters():
            assert param.requires_grad is (not frozen_embeddings)

        edge_index, edge_weight, _ = synthetic_gsp_graph.graph_dict["go"]
        output = model(edge_index.to(device), edge_weight.to(device))
        assert output.shape == (len(synthetic_gsp_graph.pert2id), 16)

        output.sum().backward()
        grad = model.pert_embeddings.weight.grad
        if frozen_embeddings:
            assert grad is None, "a frozen embedding must not accumulate gradient"
        else:
            assert grad is not None
        # The rest of the model trains either way.
        assert model.out_nn.weight.grad is not None
