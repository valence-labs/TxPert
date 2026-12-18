import torch
import torch.nn as nn

from torch_geometric.nn import Node2Vec
from torch_geometric.utils import to_undirected

from gspp.data.graphmodule import GSPGraph


class Node2VecModel(nn.Module):
    """
    Node2Vec-based model for perturbation prediction with the same interface as GNN.

    This model uses Node2Vec embeddings instead of GNN message passing layers,
    while maintaining compatibility with the GNN interface.

    Note: For best results, call train_node2vec() after initialization to pre-train
    the node2vec embeddings using the node2vec loss. Otherwise, the embeddings will
    be randomly initialized.

    Args:
        graph (GSPGraph): Graph object containing the edge index and edge weight.
        in_dim (int): Dimension of the input data (not used, kept for compatibility).
        hidden_dim (int): Dimension of the hidden layers (embedding dimension).
        out_dim (int): Dimension of the output data.
        dropout (float): Dropout rate.
        walk_length (int): Length of random walks for node2vec.
        context_size (int): Context size for node2vec training.
        walks_per_node (int): Number of walks per node.
        p (float): Return parameter for node2vec.
        q (float): In-out parameter for node2vec.
        device (str): Device to run the model on.
    """

    def __init__(
        self,
        graph: GSPGraph,
        in_dim: int = None,
        hidden_dim: int = 64,
        out_dim: int = 64,
        dropout: float = 0.0,
        walk_length: int = 20,
        context_size: int = 10,
        walks_per_node: int = 10,
        p: float = 1.0,
        q: float = 1.0,
        device: str = "cpu",
    ):
        super(Node2VecModel, self).__init__()

        out_dim = hidden_dim if out_dim is None else out_dim

        edge_index, pert2id = graph.get_combined_edges(device=device, unique=True)
        self.num_perts = len(pert2id)

        self.dropout = dropout
        self.device = device

        self.use_cntr = False
        self.cat_cntr = False

        self.edge_index = to_undirected(edge_index).to(device)

        self.node2vec = Node2Vec(
            edge_index=self.edge_index,
            embedding_dim=hidden_dim,
            walk_length=walk_length,
            context_size=context_size,
            walks_per_node=walks_per_node,
            p=p,
            q=q,
            num_negative_samples=1,
            sparse=True,
        ).to(device)

        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        ).to(device)

        print(
            "Node2Vec model initialized. Calling train_node2vec() to pre-train the embeddings..."
        )
        self.train_node2vec()

    def train_node2vec(self, epochs=100, lr=0.01, batch_size=128, verbose=True):
        """
        Pre-train node2vec embeddings using the node2vec loss.

        Args:
            epochs (int): Number of training epochs for node2vec.
            lr (float): Learning rate for node2vec training.
            batch_size (int): Batch size for training.
            verbose (bool): Whether to print training progress.

        Returns:
            List of losses per epoch
        """
        self.node2vec.train()
        loader = self.node2vec.loader(batch_size=batch_size, shuffle=True)
        optimizer = torch.optim.SparseAdam(self.node2vec.parameters(), lr=lr)

        losses = []
        for epoch in range(epochs):
            total_loss = 0
            for pos_rw, neg_rw in loader:
                optimizer.zero_grad()
                loss = self.node2vec.loss(
                    pos_rw.to(self.device), neg_rw.to(self.device)
                )
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            avg_loss = total_loss / len(loader)
            losses.append(avg_loss)

            if verbose and (epoch + 1) % 10 == 0:
                print(f"Node2Vec Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")

        self.node2vec.eval()
        return losses

    def forward(self, edge_index, edge_weight, z_intrinsic=None):
        """
        Forward pass that computes node embeddings using node2vec-style approach.

        Note: For best results, call train_node2vec() first to pre-train the embeddings.
        Otherwise, the embeddings will be randomly initialized.

        Args:
            edge_index: Edge indices (used for compatibility, but node2vec uses stored edges)
            edge_weight: Edge weights (used for compatibility)
            z_intrinsic: Intrinsic embeddings (optional, not used currently)

        Returns:
            Node embeddings of shape (num_perts, out_dim)
        """
        x = self.node2vec()
        x = self.ffn(x)
        return x
