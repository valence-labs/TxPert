"""Unit tests for the Exphormer perturbation model.

Four shipped configs select ``exphormer`` -- config-exphormer-mg and the
pretrained K562 exphormer checkpoints -- but no test constructed it, so a
coverage run put gspp/models/pert_models/exphormer.py at 8%: imports and
class bodies, nothing executed. These exercise the paths the configs use.
"""

import pytest
import torch
import torch.nn as nn

from gspp.models.pert_models.exphormer import ExphormerModel


def _model(graph, device, **overrides):
    kwargs = dict(
        graph=graph,
        layer_type="exphormer",
        num_layers=2,
        hidden_dim=32,
        out_dim=16,
        num_heads=2,
        expander_degree=3,
        device=device,
    )
    kwargs.update(overrides)
    return ExphormerModel(**kwargs).to(device)


class TestExphormerModel:
    def test_initialization(self, synthetic_gsp_graph, device):
        """The model builds one ExphormerLayer per configured layer."""
        model = _model(synthetic_gsp_graph, device, num_layers=3)

        assert isinstance(model, nn.Module)
        assert model.num_perts == len(synthetic_gsp_graph.pert2id)
        assert len(model.layers) == 3

    def test_forward_pass_shape(self, synthetic_gsp_graph, device):
        """forward() takes no arguments and returns one row per perturbation."""
        out_dim = 16
        model = _model(synthetic_gsp_graph, device, out_dim=out_dim)

        out = model()

        assert out.shape == (len(synthetic_gsp_graph.pert2id), out_dim)
        assert not torch.isnan(out).any()

    @pytest.mark.parametrize("layer_type", ["exphormer", "exphormer_w_mpnn"])
    def test_both_layer_types_run(self, synthetic_gsp_graph, device, layer_type):
        """exphormer_w_mpnn adds a GATv2 branch on the first graph's edges."""
        model = _model(synthetic_gsp_graph, device, layer_type=layer_type)

        assert model.add_mpnn is (layer_type == "exphormer_w_mpnn")
        out = model()
        assert out.shape == (len(synthetic_gsp_graph.pert2id), 16)
        assert not torch.isnan(out).any()

    @pytest.mark.parametrize("union_edge_type", ["multihot", "torch_emb"])
    def test_both_edge_type_encodings_run(
        self, synthetic_gsp_graph, device, union_edge_type
    ):
        """The two ways of distinguishing edge types take different branches."""
        model = _model(synthetic_gsp_graph, device, union_edge_type=union_edge_type)

        out = model()
        assert out.shape == (len(synthetic_gsp_graph.pert2id), 16)
        assert not torch.isnan(out).any()

    @pytest.mark.parametrize("edge_feat_map_type", ["linear", "mlp", "mlp_w_nodes"])
    def test_edge_feature_mappings_run(
        self, synthetic_gsp_graph, device, edge_feat_map_type
    ):
        """mlp_w_nodes mixes node features into the edge features; the others do not."""
        model = _model(
            synthetic_gsp_graph, device, edge_feat_map_type=edge_feat_map_type
        )

        out = model()
        assert out.shape == (len(synthetic_gsp_graph.pert2id), 16)
        assert not torch.isnan(out).any()

    def test_gradients_reach_the_embeddings_and_output(
        self, synthetic_gsp_graph, device
    ):
        """A backward pass must reach both ends of the model."""
        model = _model(synthetic_gsp_graph, device)

        model().sum().backward()

        assert model.pert_embeddings.weight.grad is not None
        assert not torch.isnan(model.pert_embeddings.weight.grad).any()
        assert model.out_nn.weight.grad is not None
        assert not torch.isnan(model.out_nn.weight.grad).any()

    @pytest.mark.parametrize("frozen_embeddings", [True, False])
    def test_frozen_embeddings_are_respected(
        self, synthetic_gsp_graph, device, frozen_embeddings
    ):
        """frozen_embeddings=True must stop the embeddings learning."""
        model = _model(synthetic_gsp_graph, device, frozen_embeddings=frozen_embeddings)

        for param in model.pert_embeddings.parameters():
            assert param.requires_grad is (not frozen_embeddings)

        model().sum().backward()
        grad = model.pert_embeddings.weight.grad
        if frozen_embeddings:
            assert grad is None, "a frozen embedding must not accumulate gradient"
        else:
            assert grad is not None

    def test_self_loops_and_expander_edges_are_added(self, synthetic_gsp_graph, device):
        """Both extra edge sets are what Exphormer adds on top of the graph."""
        with_extras = _model(synthetic_gsp_graph, device)
        assert with_extras.expander_edge_index.shape[0] == 2

        without = _model(
            synthetic_gsp_graph, device, add_self_loops=False, expander_degree=0
        )
        out = without()
        assert out.shape == (len(synthetic_gsp_graph.pert2id), 16)
