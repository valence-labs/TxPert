from typing import Dict

import torch
import torch.nn as nn
import numpy as np
import pandas as pd


from gspp.data.graphmodule import GSPGraph
import pickle
from pathlib import Path


def embedding_df_to_pert_dict(embedding_df, level="gene_name"):
    return embedding_df.groupby(level=level).apply(lambda x: x.values).to_dict()


def _load_pert_embeddings(path: str) -> Dict[str, np.ndarray]:
    """
    Load precomputed perturbation embeddings from disk.

    Supported formats:
        - ``.pkl`` / ``.pickle``: a dict mapping gene name -> embedding vector
        - ``.parquet`` / ``.csv``: a table indexed by ``gene_name`` (one row per
          embedding; repeated gene names are averaged downstream)
    """
    suffix = Path(path).suffix.lower()
    if suffix in (".pkl", ".pickle"):
        with open(path, "rb") as f:
            return pickle.load(f)
    if suffix == ".parquet":
        df = pd.read_parquet(path)
    elif suffix == ".csv":
        df = pd.read_csv(path, index_col=0)
        df.index.rename("gene_name", inplace=True)
    else:
        raise ValueError(f"Unsupported embedding file format: {path}")
    return embedding_df_to_pert_dict(df)


def create_node_feat(
    pert2id: Dict[str, int], feat_path: str, device: str = "cpu"
) -> torch.Tensor:
    """
    Create node features from precomputed embeddings.

    Args:
        pert2id: Dictionary mapping perturbation names to IDs
        feat_path: Path to the precomputed embeddings (see ``_load_pert_embeddings``)
        device: Device to place the tensor on

    Returns:
        Tensor of shape (num_perts, embedding_dim) aligned with pert IDs
    """
    pert2emb = _load_pert_embeddings(feat_path)

    # Get embedding dimension from first available embedding
    sample_emb = next(iter(pert2emb.values()))
    if isinstance(sample_emb, np.ndarray):
        emb_dim = sample_emb.shape[-1] if sample_emb.ndim > 1 else len(sample_emb)
    else:
        emb_dim = len(sample_emb)

    num_perts = len(pert2id)
    pert_embeddings = torch.randn(
        num_perts, emb_dim, dtype=torch.float32, device=device
    )

    cnt_found = 0
    # Fill in embeddings for each pert ID
    for pert_name, pert_id in pert2id.items():
        if pert_name in pert2emb:
            cnt_found += 1
            emb = pert2emb[pert_name]
            if isinstance(emb, np.ndarray):
                if emb.ndim == 2:
                    emb = emb.mean(axis=0)
                elif emb.ndim > 2:
                    emb = emb.flatten()
                pert_embeddings[pert_id] = torch.from_numpy(emb).float()
            else:
                pert_embeddings[pert_id] = torch.tensor(emb, dtype=torch.float32)

    print(f"Loaded {cnt_found}/{num_perts} embeddings from {feat_path}.")
    return pert_embeddings


class NodeFeatMLP(nn.Module):
    """
    Node feature-based MLP model for perturbation prediction with the same interface as GNN.

    This model uses precomputed node features (e.g., language-model gene embeddings) or learnable
    embeddings as input, which are then passed through a feed-forward network to produce node embeddings.
    Missing perturbations are filled with random initialization.

    Args:
        graph (GSPGraph): Graph object containing the edge index and edge weight.
        in_dim (int): Dimension of the input data (used as node_feat_dim for learnable embeddings).
        hidden_dim (int): Dimension of the hidden layers (embedding dimension).
        out_dim (int): Dimension of the output data.
        dropout (float): Dropout rate.
        node_feat_name (str): "learnable" for learned embeddings, or "precomputed" to load
            embeddings from ``node_feat_path``.
        node_feat_path (str): Path to precomputed embeddings (pickle dict, parquet or csv
            indexed by gene name). Required when ``node_feat_name == "precomputed"``.
        device (str): Device to run the model on.
    """

    def __init__(
        self,
        graph: GSPGraph,
        in_dim: int = None,
        hidden_dim: int = 64,
        out_dim: int = 64,
        dropout: float = 0.0,
        node_feat_name: str = "learnable",
        node_feat_path: str = None,
        device: str = "cpu",
    ):
        super(NodeFeatMLP, self).__init__()

        out_dim = hidden_dim if out_dim is None else out_dim

        # Extract pert2id and num_perts from graph
        _, _, pert2id = next(iter(graph.graph_dict.values()))
        self.num_perts = len(pert2id)
        pert2id = graph.pert2id

        if node_feat_name == "learnable":
            # Use learnable embeddings
            node_feat_dim = in_dim if in_dim is not None else hidden_dim
            self.node_feats = nn.Parameter(
                torch.randn(
                    self.num_perts, node_feat_dim, dtype=torch.float32, device=device
                )
            )
            self.node_feat_dim = node_feat_dim
        else:
            # Use precomputed embeddings
            if node_feat_name != "precomputed" or node_feat_path is None:
                raise ValueError(
                    "node_feat_name must be 'learnable', or 'precomputed' together with "
                    f"node_feat_path (got node_feat_name={node_feat_name!r}, "
                    f"node_feat_path={node_feat_path!r})"
                )
            self.node_feats = create_node_feat(
                pert2id, feat_path=node_feat_path, device=device
            ).requires_grad_(False)
            self.node_feat_dim = self.node_feats.size(1)

        self.dropout = dropout
        self.device = device

        self.use_cntr = False
        self.cat_cntr = False

        self.ffn = nn.Sequential(
            nn.Linear(self.node_feat_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        ).to(device)

    def forward(self, edge_index, edge_weight, z_intrinsic=None):
        """
        Forward pass that computes node embeddings using node features.

        Args:
            edge_index: Edge indices (used for compatibility, ignored in this model)
            edge_weight: Edge weights (used for compatibility, ignored in this model)
            z_intrinsic: Intrinsic embeddings (optional, not used currently)

        Returns:
            Node embeddings of shape (num_perts, out_dim)
        """
        x = self.ffn(self.node_feats)

        return x
