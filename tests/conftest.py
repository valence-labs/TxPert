"""Shared pytest fixtures for GSP test suite."""

import os

# Before torch: the determinism tests call torch.use_deterministic_algorithms,
# and cuBLAS then refuses to run unless this is set in the environment. Setting
# it from inside the test is too late -- cuBLAS reads it when it creates its
# handle -- so the suite failed for anyone who had not exported it by hand.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

# E402: these must come after the os.environ line above, not before it.
import pytest  # noqa: E402
import torch  # noqa: E402
import numpy as np  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

# ============================================================================
# Pytest configuration
# ============================================================================


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "slow_training: marks tests that run more than 2 training epochs "
        "(automatically skipped in CI)",
    )


def pytest_collection_modifyitems(config, items):
    """Auto-skip slow_training tests in CI (detected via CI/GITHUB_ACTIONS)."""
    if not (os.getenv("CI") or os.getenv("GITHUB_ACTIONS")):
        return

    skip_slow_training = pytest.mark.skip(
        reason="Skipping slow training tests in CI (>2 training epochs, too slow for CI)"
    )
    for item in items:
        if "slow_training" in item.keywords:
            item.add_marker(skip_slow_training)


# ============================================================================
# Test Fixtures
# ============================================================================


@pytest.fixture
def synthetic_graph(synthetic_pert2id):
    """
    Create a small synthetic graph for fast unit testing.

    Returns:
        tuple: (edge_index, edge_weight, pert2id)
            - edge_index: torch.Tensor of shape (2, num_edges)
            - edge_weight: torch.Tensor of shape (num_edges,)
            - pert2id: dict mapping gene names to integer IDs
    """
    num_nodes = len(synthetic_pert2id)
    num_edges = 20

    # Create random edges (ensure they're valid indices)
    edge_index = torch.randint(0, num_nodes, (2, num_edges), dtype=torch.long)
    edge_weight = torch.rand(num_edges, dtype=torch.float32)

    return (edge_index, edge_weight, synthetic_pert2id)


@pytest.fixture
def synthetic_adata():
    """
    Create minimal AnnData object for model testing.

    Returns:
        anndata.AnnData: Small synthetic dataset with:
            - 100 cells (50 control, 50 perturbed)
            - 100 genes
            - Basic annotations for condition, cell_type
    """
    import anndata as ad

    n_obs = 100
    n_vars = 100

    # Random expression matrix
    X = np.random.randn(n_obs, n_vars).astype(np.float32)

    # Create AnnData
    adata = ad.AnnData(X)

    # Add observations
    adata.obs["condition"] = ["ctrl"] * 50 + ["pert"] * 50
    adata.obs["condition_name"] = ["K562_ctrl_1+1"] * 50 + [
        f"K562_GENE{i}_1+1" for i in range(1, 51)
    ]
    adata.obs["cell_type"] = "K562"
    adata.obs["perturbation"] = ["ctrl"] * 50 + [f"GENE{i}" for i in range(1, 51)]

    # Add variable names
    adata.var_names = [f"gene_{i}" for i in range(n_vars)]

    return adata


@pytest.fixture
def synthetic_pert2id():
    """
    Create simple perturbation to ID mapping for testing.

    Returns:
        dict: Mapping from gene names to integer IDs
    """
    return {
        "GENE1": 0,
        "GENE2": 1,
        "GENE3": 2,
        "GENE4": 3,
        "GENE5": 4,
        "GENE6": 5,
        "GENE7": 6,
        "GENE8": 7,
        "GENE9": 8,
        "GENE10": 9,
    }


# synthetic_gene2id removed - gpt-embeddings architecture no longer uses gene2id


@pytest.fixture
def temp_cache_dir():
    """
    Create temporary directory for caching test data.

    Yields:
        Path: Temporary directory path
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        yield Path(tmp_dir)


@pytest.fixture
def synthetic_graph_dict(synthetic_graph):
    """
    Create a simple graph dictionary mimicking GSPGraph structure.

    Returns:
        dict: Dictionary with graph data for different graph types
    """
    edge_index, edge_weight, pert2id = synthetic_graph

    return {
        "go": (edge_index.clone(), edge_weight.clone(), pert2id),
        "string": (edge_index.clone(), edge_weight.clone(), pert2id),
    }


@pytest.fixture
def synthetic_gsp_graph(synthetic_graph_dict, synthetic_pert2id):
    """
    Create a GSPGraph object for testing.

    Returns:
        GSPGraph: Graph object with synthetic data
    """
    import torch
    from typing import List, Tuple, Dict

    # Create a minimal GSPGraph object
    class MockGSPGraph:
        def __init__(self, graph_dict, pert2id):
            self.graph_dict = graph_dict
            self.pert2id = pert2id
            self.node_feat = None

        def get_combined_edges(
            self, kg_list: List[str] = None, device: str = "cpu", unique: bool = True
        ) -> Tuple[torch.Tensor, Dict[str, int]]:
            """Mock implementation of get_combined_edges for testing."""
            _, _, pert2id = next(iter(self.graph_dict.values()))

            all_edge_indices = []
            for name, G in self.graph_dict.items():
                if kg_list is not None and name not in kg_list:
                    continue
                G_edge_index, G_edge_weight, _ = G
                G_edge_index = G_edge_index.to(device, dtype=torch.long)
                all_edge_indices.append(G_edge_index)

            if len(all_edge_indices) == 0:
                raise ValueError(f"No graphs found matching kg_list={kg_list}")

            edge_index = torch.cat(all_edge_indices, dim=1)

            if unique:
                edge_index = torch.unique(edge_index, dim=1)

            return edge_index, pert2id

    return MockGSPGraph(synthetic_graph_dict, synthetic_pert2id)


@pytest.fixture
def minimal_config():
    """
    Create minimal model configuration for testing.

    Returns:
        dict: Basic configuration dictionary
    """
    return {
        "model": {
            "model_type": "txpert",
            "hidden_dim": 64,
            "latent_dim": 32,
            "dropout": 0.1,
            "use_batch_norm": True,
            "use_layer_norm": False,
            "omit_cntr": False,
            "mse_weight": 1.0,
            "cntr_model": {
                "model_type": "mlp",
                "use_batch_norm": True,
                "use_layer_norm": False,
            },
            "pert_model": {
                "model_type": "gnn",
                "layer_type": "gatv2",
                "num_layers": 2,
                "skip": "none",
                "use_edge_weight": False,
            },
        },
        "training": {
            "epochs": 3,
            "lr": 0.001,
            "seed": 42,
            "fully_deterministic": True,
        },
    }


@pytest.fixture
def device():
    """
    Get device for testing (CPU by default, CUDA if available).

    Returns:
        str: 'cuda' if available, otherwise 'cpu'
    """
    return "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(autouse=True)
def reset_random_seeds():
    """
    Reset random seeds before each test for reproducibility.

    This fixture runs automatically before each test.
    """
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
        torch.cuda.manual_seed_all(42)
