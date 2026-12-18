from pathlib import Path

import torch
import torch.nn as nn

from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR, LinearLR, SequentialLR

from torch_geometric.nn import GATv2Conv, GCNConv, GINConv, GATConv

ACTIVATION_DICT = {
    "relu": nn.ReLU(),
    "leaky_relu": nn.LeakyReLU(negative_slope=0.2),
    "elu": nn.ELU(),
    "gelu": nn.GELU(),
    "none": None,
    "abs": torch.abs,
    "id": lambda x: x,
}

GNN_DICT = {
    "gcn": GCNConv,
    "gin": GINConv,
    "gat": GATConv,
    "gat_v2": GATv2Conv,
}

SCHEDULER_DICT = {
    "cosine": CosineAnnealingLR,
    "step": StepLR,
    "linear": LinearLR,
    "sequential": SequentialLR,
    "none": None,
}

### This is where we need to change the path to the data
# File locations
import os

# Local data directory (graphs, gene sets, etc - checked into git)
DATA_DIR = Path(__file__).parent.parent / "data"

# Single base path for all external data (user configurable)
# Priority: 1) Environment variable 2) Default fallback
GSP_BASE_PATH = Path(
    os.getenv(
        "GSP_BASE_PATH",
        str(DATA_DIR),  # Default: the repository's data/ directory
    )
)

# Standard subdirectories under base path
PREPROCESSED_DIR = GSP_BASE_PATH / "preprocessed"  # Preprocessed datasets
CACHE_DIR = GSP_BASE_PATH / "cache"  # Cached h5ad files

# Derived paths
GRAPHS_DIR = DATA_DIR / "graphs"
CHECKPOINT_DIR = CACHE_DIR / "checkpoints"

# Backward compatibility aliases
GRAPH_CACHE_DIR = (
    GSP_BASE_PATH  # For graphmodule.py which stores graphs/ and embeddings/ here
)

# Released TxPert data + checkpoints (Zenodo record, see gspp/public_data.py)
PUBLIC_DATA_DIR = Path(os.getenv("TXPERT_PUBLIC_DATA_DIR", GSP_BASE_PATH / "public_release"))

# Note: AUXILIARY_DIR removed - was never actually used in code


def ensure_cache_directories(verbose: bool = True) -> None:
    """
    Create cache directories if they don't exist.

    Call this from main.py or other entry points to ensure required
    directories exist before training/inference.

    Args:
        verbose: If True, print messages when creating directories
    """
    if os.getenv("GSP_SKIP_PATH_VALIDATION") == "1":
        return

    for path_name, path in [
        ("CACHE_DIR", CACHE_DIR),
        ("CHECKPOINT_DIR", CHECKPOINT_DIR),
    ]:
        if not path.exists():
            if verbose:
                print(f"Creating {path_name}: {path}")
            path.mkdir(parents=True, exist_ok=True)


GENE_NAME = "gene_name"  # <- this is the column that will match pert2id (I think)
# the other 'must use' column (beyond this demo), is 'is_control', which is a boolean mask to get only the controls
CONTROL = "control"
CELL_TYPE = "cell_line"
CONDITION_NAME = "condition_name"
CONDITION = "condition"
DOSE = "dose"
IS_CONTROL = "is_control"
BATCH = "batch"
BATCH_RAW = "batch_num"
CONTROL_LABEL = "ctrl"


TRAIN = "train"
TEST = "test"
VAL = "val"

FAST = "fast"
EXTENDED = "extended"
SLOW = "slow"

# dictionary keys used when passing results around, especially from the predictor to the evaluation functions
RES_PRED = "pred"
RES_TRUTH = "truth"
RES_PERT_CAT = "pert_cat"
RES_DOSE_CAT = "dose_cat"
RES_CELL_TYPE = "cell_type"
RES_EXP_BATCH = "experimental_batch"


class ObsmKey:
    # Any .obsm key works as an embedding; "raw" means adata.X itself.
    RAW = "raw"
