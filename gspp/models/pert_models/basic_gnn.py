from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from gspp.data.graphmodule import GSPGraph

from gspp.constants import GNN_DICT


class GNN(nn.Module):
    """
    Basic GNN model for perturbation prediction (similar but not limited to GEARS perturbation GNN)

    Args:
        in_dim (int): Dimension of the input data.
        graph (GSPGraph): Graph object containing the edge index, edge weight and optional precomputed input node features.
        node_feat_dict (Dict[str, torch.Tensor]): Dictionary containing the precomputed input node features.
        layer_type (str): Type of GNN layer to use (see GNN_DICT for few options).
        num_layers (int): Number of GNN layers.
        skip (str): Type of skip connection to use.
        hidden_dim (int): Dimension of the hidden layers.
        out_dim (int): Dimension of the output data.
        dropout (float): Dropout rate.
        num_heads (int): Number of heads for multi-head attention.
        concat (bool): Whether to concatenate the multi-head attention outputs (sum aggregation if `False`).
        add_self_loops (bool): Whether to add self-loops to the graph.
        use_edge_weight (bool): Whether to use edge weights.
        frozen_embeddings (bool): Whether to freeze the perturbation embeddings passed by graph module during training.
        device (str): Device to run the model on.
    """

    def __init__(
        self,
        graph: GSPGraph,
        in_dim: int = None,
        layer_type: str = "gat_v2",
        num_layers: int = 4,
        skip: Literal[
            "none", "skip_cat", "skip_cat_learned", "skip_sum_learned"
        ] = "none",
        hidden_dim: int = 64,
        out_dim: int = 64,
        dropout: float = 0.0,
        num_heads: int = 2,
        concat: bool = False,
        add_self_loops: bool = False,
        use_edge_weight: bool = False,
        frozen_embeddings: bool = False,
        use_struc_feat: bool = False,  # Not used in basic_gnn, kept for config compatibility
        device: str = "cpu",
    ):
        super(GNN, self).__init__()

        out_dim = hidden_dim if out_dim is None else out_dim

        if "gat" not in layer_type:
            concat = False

        pert2id = next(iter(graph.graph_dict.values()))[-1]
        self.num_perts = len(pert2id)
        node_feat = graph.node_feat

        self.num_layers = num_layers
        self.skip = skip
        self.concat = concat
        self.heads = num_heads
        self.use_edge_weight = use_edge_weight
        self.dropout = dropout
        self.device = device

        self.use_cntr = False
        self.cat_cntr = False

        self.map_x_first = False

        in_dim = hidden_dim if in_dim is None else in_dim

        if node_feat is not None:
            emb_matrix = graph.node_feat
            self.pert_embeddings = nn.Embedding.from_pretrained(
                embeddings=emb_matrix, freeze=frozen_embeddings
            )
            emb_dim = self.pert_embeddings.embedding_dim
            self.embedding_mlp = nn.Linear(emb_dim, in_dim)
            self.map_x_first = True
        else:
            # fallback: learn from scratch
            self.pert_embeddings = nn.Embedding(
                num_embeddings=self.num_perts, embedding_dim=in_dim, device=device
            )
            if frozen_embeddings:
                self.pert_embeddings.weight.requires_grad = False

        gnn_layer = GNN_DICT[layer_type]

        self.gnn_layers = nn.ModuleList()
        self.skip_layers = nn.ModuleList()

        res_dim = 0
        for idx in range(num_layers):
            self.gnn_layers.append(
                gnn_layer(
                    in_dim,
                    hidden_dim,
                    edge_dim=1 if use_edge_weight else None,
                    heads=num_heads,
                    concat=concat,  # if idx < num_layers - 1 else False,
                    add_self_loops=add_self_loops,
                )
            )

            if "skip" in skip:
                res_dim = in_dim
                if "learned" in skip:
                    self.skip_layers.append(nn.Linear(in_dim, hidden_dim))
                    res_dim = hidden_dim
                if "cat" not in skip:
                    res_dim = 0

            in_dim = (
                res_dim + num_heads * hidden_dim if concat else res_dim + hidden_dim
            )
        self.out_nn = nn.Linear(in_dim, out_dim)

    def forward(self, edge_index, edge_weight, z_intrinsic=None):

        x = self.pert_embeddings(torch.arange(self.num_perts, device=self.device))

        if self.map_x_first:
            x = self.embedding_mlp(x)

        if not self.use_edge_weight:
            edge_weight = None

        for idx, layer in enumerate(self.gnn_layers):
            if "skip" in self.skip:
                res = x

                if "learned" in self.skip:
                    res = self.skip_layers[idx](res)

            x = layer(x, edge_index, edge_attr=edge_weight)

            if self.skip == "none":
                pass
            elif "sum" in self.skip:
                x = (
                    x + res
                    if not self.concat
                    else x + torch.cat(self.heads * [res], dim=-1)
                )
            elif "cat" in self.skip:
                x = torch.cat([x, res], dim=-1)

            x = F.leaky_relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.out_nn(x)
        x = F.leaky_relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        return x
