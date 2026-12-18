from typing import Any, Union, List, Dict, Optional, Tuple
from omegaconf import ListConfig, DictConfig, OmegaConf

import os
from pathlib import Path
import torch
import random
import pandas as pd
import sys
import warnings
import numpy as np
import torch.nn as nn
from gspp.data.datamodule import _get_id2pert
import importlib
import types


from collections import defaultdict

from gspp.utils import read_pickle_in_chunks
from typing import Callable
from gspp import constants as cs
from gspp.registry import graph_registry

GRAPH_TYPES = [
    "string",
    "go_top_50",
    "dense",
]


EDGE_MODES = ("top", "threshold", "cossim-threshold", "percentile")
# Modes that implement the "-abs" variant, i.e. compare absolute values. The
# other modes have no such branch, so accepting "-abs" on them would silently
# keep every edge.
ABS_MODES = ("cossim-threshold", "percentile")
# Modes the chunked reader can apply as it goes. "threshold" is per target and
# needs the whole network, so it is only available via process_graph.
CHUNKED_MODES = ("cossim-threshold", "percentile", "top")


def edge_mode_base(name):
    """The mode name without its "-abs" suffix."""
    if name is None:
        return None
    return name[: -len("-abs")] if name.endswith("-abs") else name


def parse_edge_mode(mode):
    """Split an edge-selection mode into its name and its numeric argument.

    ``"percentile_75"`` -> ``("percentile", 75)``. The argument is whatever
    follows the last underscore, so a name may itself contain one: both
    ``cossim-threshold_90`` and ``cossim_threshold_90`` are accepted and
    normalize to ``"cossim-threshold"``. ``-abs`` / ``_abs`` may be appended to
    the name to filter on absolute values.

    Returns ``(None, None)`` for ``None``, so callers can branch on the name
    without checking for it twice.
    """
    if mode is None:
        return None, None
    if "_" not in mode:
        raise ValueError(
            f"Edge mode {mode!r} has no argument; expected e.g. 'percentile_75'. "
            f"Known modes: {list(EDGE_MODES)}."
        )
    name, _, arg = mode.rpartition("_")
    try:
        arg = int(arg)
    except ValueError:
        raise ValueError(
            f"Edge mode {mode!r} must end with an integer argument, got {arg!r}."
        ) from None
    name = name.replace("_", "-")
    base = edge_mode_base(name)
    if base not in EDGE_MODES:
        raise ValueError(
            f"Unknown edge mode {base!r} (from {mode!r}). Known modes: {list(EDGE_MODES)}."
        )
    if name != base and base not in ABS_MODES:
        raise ValueError(
            f"Edge mode {base!r} has no absolute-value variant (from {mode!r}). "
            f"'-abs' is available for: {list(ABS_MODES)}."
        )
    return name, arg


def cossim_threshold(arg: int) -> float:
    """Cosine-similarity cut-off from a percentage argument.

    The mode's argument is a percentage ("cossim-threshold_90"), while the
    similarities it is compared against are in [-1, 1], so it has to be scaled
    before use.
    """
    threshold = arg / 100
    if not 0 <= threshold <= 1:
        raise ValueError(
            f"Cosine similarity threshold must be between 0 and 100, got {arg}."
        )
    if threshold < 0.1:
        warnings.warn(
            f"Cosine similarity threshold {threshold} is very low; "
            "nearly every edge will be kept.",
            stacklevel=2,
        )
    return threshold


def embedding_df_to_pert_dict(embedding_df, level="gene_name"):
    return embedding_df.groupby(level=level).apply(lambda x: x.values).to_dict()


def fill_missing_perts(embeddings_dict, all_perts, mode="kaiming_normal"):
    """Give every perturbation an embedding, inventing one where none exists.

    The stand-in has to match the real embeddings' shape. The width used to
    come from ``len(...)`` of a stored value, but those are shaped
    ``(1, dim)``, so ``len`` returned 1 and a missing perturbation got a
    length-1 vector. get_combined_emb_matrix then padded the row to width
    with NaN and re-randomized the padding, so the fill was neither the
    requested mode nor a consistent width.
    """
    if not embeddings_dict:
        raise ValueError("No embeddings to take a shape from")

    reference = np.asarray(next(iter(embeddings_dict.values())))
    shape, dim = reference.shape, reference.shape[-1]

    pert2emb = {}
    for pert in all_perts:
        if pert in embeddings_dict:
            pert2emb[pert] = embeddings_dict[pert]
        elif mode == "kaiming_normal":
            pert2emb[pert] = kaiming_vector(dim).reshape(shape)
        elif mode == "zeros":
            pert2emb[pert] = np.zeros(shape, dtype=reference.dtype)
        elif mode == "random":
            pert2emb[pert] = np.random.rand(dim).reshape(shape)
        else:
            raise ValueError("Invalid mode for fixing missing perturbations")
    return pert2emb


def kaiming_vector(dim=128, nonlinearity="relu"):
    emb = torch.empty(1, dim)
    torch.nn.init.kaiming_normal_(emb, nonlinearity=nonlinearity)
    # Remove the extra dimension and convert to a NumPy array
    return emb.squeeze(0).numpy()


def kaiming_embedding(dim=128):
    perts = _get_id2pert().values()
    embeddings = torch.empty(len(perts), dim)
    df = pd.DataFrame(embeddings, index=perts)
    df.index.rename("gene_name", inplace=True)
    return df


def random_embedding(dim=128):
    perts = _get_id2pert().values()
    embeddings = np.random.rand(len(perts), dim)
    df = pd.DataFrame(embeddings, index=perts)
    df.index.rename("gene_name", inplace=True)
    return df


FEATURES: Dict[str, Callable] = {
    "random": random_embedding,
    "kaiming_normal": kaiming_embedding,
}


def get_combined_emb_matrix(pert2id, node_feat_dict):
    df = pd.DataFrame(index=pert2id.keys())

    for feat_name, feat_dict in node_feat_dict.items():
        processed_dict = {k: v.flatten() for k, v in feat_dict.items()}

        feat_df = pd.DataFrame.from_dict(
            processed_dict,
            orient="index",
        )
        feat_dim = feat_df.shape[1]
        cols = [f"{feat_name}_{i}" for i in range(feat_dim)]
        feat_df.columns = cols

        feat_df = feat_df.reindex(index=pert2id.keys())

        df = pd.concat([df, feat_df], axis=1)

    emb_matrix = torch.tensor(
        df.values.astype(float),
        dtype=torch.float32,
    )

    mask = torch.isnan(emb_matrix)
    if mask.any():
        rand = torch.empty_like(emb_matrix)
        nn.init.kaiming_normal_(rand, nonlinearity="linear")
        emb_matrix[mask] = rand[mask]

    return emb_matrix


def _ensure_numpy_pickle_compat() -> None:
    """Expose NumPy 1.x core modules under the NumPy ≥2 namespace expected by serialized pickles."""
    try:
        import numpy._core.numeric  # type: ignore  # noqa: F401

        return
    except ModuleNotFoundError:
        pass

    core_module = sys.modules.get("numpy._core")
    if core_module is None:
        np_core = getattr(np, "core", None)
        if np_core is None:
            return

        core_module = types.ModuleType("numpy._core")
        core_module.__dict__.update(np_core.__dict__)
        core_module.__package__ = "numpy"
        core_module.__path__ = getattr(np_core, "__path__", [])
        sys.modules["numpy._core"] = core_module
        if not hasattr(np, "_core"):
            setattr(np, "_core", core_module)

    submodules = (
        "numeric",
        "multiarray",
        "umath",
        "fromnumeric",
        "function_base",
        "records",
        "shape_base",
    )

    for name in submodules:
        alias = f"numpy._core.{name}"
        if alias in sys.modules:
            continue
        try:
            module = importlib.import_module(f"numpy.core.{name}")
        except ModuleNotFoundError:
            continue
        sys.modules[alias] = module
        setattr(core_module, name, module)


_ensure_numpy_pickle_compat()


class GSPGraph:
    """
    Class to create graphs from raw data and downsample them. Several graph types can be combined in one model.

    Args:
        pert2id (dict): Dictionary mapping perturbations to IDs.
        feat_types (List[str]): The types of node features to use.
        union_feats (bool): Whether to use union of nodes from all graphs to calculate the node features.
        graph_cfg (Union[str, List, Dict]): The type of graph including optional arguments.
            - str: Provide graph type (e.g. "string", "go_top_50", "dense").
            - List: Provide a list of graph types, e.g., ["go_top_50", "string"].
            - Dict: Provide a dictionary with graph identifiers as keys and optional arguments as values, e.g., {"graph1": {"graph_type": "string",...}, "graph2": {"graph_type": "go_top_50",...}}.
        cache_dir (str): The directory to store the graphs and embeddings
            (default: ``$GSP_BASE_PATH``).
        frozen_embeddings (bool): Whether to freeze the node embeddings (i.e. disable gradient updates).
    """

    def __init__(
        self,
        pert2id: Dict[str, int],
        feat_types: List[str] = [],
        union_feats: bool = True,
        graph_cfg: Union[str, List, Dict] = "go",
        cache_dir: Optional[str] = None,
        frozen_embeddings: bool = True,
        custom_graphs: Dict[str, Dict[str, Any]] = None,
    ):
        """
        Args:
            custom_graphs: Dict of custom graph types to register ad-hoc.
                Format: {
                    "my_graph": {
                        "format": "csv",  # or "parquet", "pickle", "pickle_large"
                        "path": "/path/to/graph.csv",
                        # Optional process_graph args
                        "reduce2perts": True,
                        ...
                    }
                }
        """
        self.pert2id = pert2id
        self.cache_dir = (
            str(cache_dir) if cache_dir is not None else str(cs.GSP_BASE_PATH)
        )
        self.frozen_embeddings = frozen_embeddings  # Store the flag

        # Register ad-hoc custom graphs if provided
        if custom_graphs:
            for graph_type, metadata in custom_graphs.items():
                # Create loader function for this custom graph
                loader_func = self._create_custom_graph_loader(metadata)
                graph_registry.register(graph_type, loader_func)

        if isinstance(graph_cfg, str):
            graph_cfg = {graph_cfg: {"graph_type": graph_cfg}}
        elif isinstance(graph_cfg, ListConfig):
            graph_cfg = {
                graph_type: {"graph_type": graph_type} for graph_type in graph_cfg
            }

        if isinstance(feat_types, str):
            feat_types = [feat_types]

        # Record configured graph types up front (the loop below pops
        # 'graph_type' out of graph_args); used for gene-coverage checks.
        self._configured_graph_types = [
            a.get("graph_type", "string") for a in graph_cfg.values()
        ]

        # Create the graph dictionary
        self.graph_dict = {}
        self.node_feat = None
        for graph_name, graph_args in graph_cfg.items():
            if isinstance(graph_args, DictConfig):
                graph_args = OmegaConf.to_container(graph_args, resolve=True)

            graph_type = graph_args.pop("graph_type", "string")
            feat_type = graph_args.pop("feat_type", "learned")
            p_downsample = graph_args.pop("p_downsample", 1.0)
            p_rewire_src = graph_args.pop("p_rewire_src", 0.0)
            p_rewire_tgt = graph_args.pop("p_rewire_tgt", 0.0)
            random_seed = graph_args.pop("random_seed", 42)
            seed_downsample = graph_args.pop("seed_downsample", None)

            graph = self.create_graph(graph_type, graph_args)

            # Donwsample graph if desired
            if p_downsample < 1.0:
                # downsample_graph's third parameter is seed_downsample, so this
                # used to pass random_seed there and silently ignore a configured
                # seed_downsample. Prefer the specific seed, fall back to the
                # general one so an existing config still reproduces.
                graph = self.downsample_graph(
                    graph,
                    p_downsample,
                    random_seed if seed_downsample is None else seed_downsample,
                )

            if p_rewire_src > 0.0 or p_rewire_tgt > 0.0:
                print("Rewiring graph with p_rewires:", (p_rewire_src, p_rewire_tgt))
                graph = self.random_rewire(
                    graph,
                    p_rewire_src=p_rewire_src,
                    p_rewire_tgt=p_rewire_tgt,
                    random_seed=random_seed,
                )

            self.graph_dict[graph_name] = graph

            if not union_feats and len(feat_types) > 0:
                _, _, pert2id = graph

                node_feat_dict = {}
                for feat_type in feat_types:
                    node_feat_dict[feat_type] = self.create_node_feat(feat_type)

                if self.node_feat is None:
                    self.node_feat = {}
                self.node_feat[graph_name] = get_combined_emb_matrix(
                    pert2id, node_feat_dict
                )

        if union_feats:
            if len(feat_types) > 0:
                # Derive union of perturbations from all graphs
                self.all_perts = []
                for _, _, pert2id in self.graph_dict.values():
                    self.all_perts.extend(list(pert2id.keys()))

                self.all_perts = list(set(self.all_perts))

                node_feat_dict = {}
                for feat_type in feat_types:
                    node_feat_dict[feat_type] = self.create_node_feat(feat_type)

                pert2id_all_perts = {
                    pert: self.pert2id[pert]
                    for pert in self.all_perts
                    if pert in self.pert2id
                }
                self.node_feat = get_combined_emb_matrix(
                    pert2id_all_perts, node_feat_dict
                )

    def _create_custom_graph_loader(self, metadata: Dict[str, Any]) -> Callable:
        """
        Create a loader function for a custom graph based on its metadata.

        Args:
            metadata: Dict with format, path, and optional processing args

        Returns:
            Loader function that takes graph_args and returns a graph
        """
        format_type = metadata.get("format", "csv")
        path = metadata["path"]

        # Extract optional processing args
        process_args = {
            k: v for k, v in metadata.items() if k not in ["format", "path"]
        }

        def custom_loader(graph_args: Dict[str, Any] = None):
            """Loader function for custom graph."""
            # Merge metadata args with runtime args
            merged_args = {**process_args, **(graph_args or {})}

            if format_type == "csv":
                network = pd.read_csv(path)
                return self.process_graph(network, **merged_args)
            elif format_type == "parquet":
                network = pd.read_parquet(path)
                return self.process_graph(network, **merged_args)
            elif format_type == "pickle":
                network = pd.read_pickle(path)
                return self.process_graph(network, **merged_args)
            elif format_type == "pickle_large":
                return self.process_large_network(path, **merged_args)
            else:
                raise ValueError(f"Unsupported graph format: {format_type}")

        return custom_loader

    def create_graph(self, graph_type: str, graph_args: Dict[str, Any] = None):
        """
        Load the graph based on the graph type.

        First checks the graph registry for custom types, then falls back to built-in types.
        """
        # Check if graph type is in registry (custom graphs)
        loader_func = graph_registry.get(graph_type)
        if loader_func is not None:
            return loader_func(graph_args)

        # File-based edge-list networks share a single path/reader (also used by
        # configured_gene_universe for coverage checks).
        network = self._load_network_df(graph_type)
        if network is not None:
            return self.process_graph(network, **graph_args)

        if graph_type == "dense":
            edge_index = torch.combinations(torch.arange(len(self.pert2id)), r=2).t()
            edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
            edge_weight = torch.ones(edge_index.size(1), dtype=torch.float)
            return edge_index, edge_weight, self.pert2id

        # Get available types for better error message
        built_in_types = GRAPH_TYPES
        custom_types = graph_registry.get_all_types()
        all_types = sorted(set(built_in_types + custom_types))
        raise ValueError(
            f"Graph type '{graph_type}' not found.\n"
            f"Available types: {all_types}\n"
            f"To add a custom graph, use the custom_graphs parameter or register via graph_registry."
        )

    def _load_network_df(self, graph_type: str):
        """Load the raw edge-list DataFrame for file-based graph types, else None.

        Single source of network-file paths, reused by create_graph and
        configured_gene_universe. Non-file types (prebuilt/large/dense/custom)
        return None.
        """
        # Shipped graphs live in the repo's data/graphs/. A graph directory under
        # cache_dir takes precedence, so a user can point at their own copy, but
        # the repo copy is the fallback: setting GSP_BASE_PATH elsewhere must not
        # make a graph that ships with the repo disappear.
        paths = {
            "go_top_50": ("graphs/go/go_top_50.csv", "csv"),
            "string": ("graphs/string/v11.5.parquet", "parquet"),
        }
        if graph_type not in paths:
            return None
        rel, fmt = paths[graph_type]
        path = str(Path(self.cache_dir) / rel)
        if not os.path.exists(path):
            path = str(cs.DATA_DIR / rel)
        if fmt == "csv":
            return pd.read_csv(path)
        if fmt == "parquet":
            return pd.read_parquet(path)
        return pd.read_pickle(path)

    @staticmethod
    def _network_gene_set(network: pd.DataFrame) -> set:
        """Gene symbols appearing in an edge-list network (both endpoints)."""
        for a, b in (("regulator", "target"), ("source", "target"), ("gene1", "gene2")):
            if a in network.columns and b in network.columns:
                return set(network[a].astype(str)) | set(network[b].astype(str))
        raise ValueError(
            "Network must have regulator/target, source/target, or gene1/gene2 columns"
        )

    def configured_gene_universe(self) -> Optional[set]:
        """Union of gene symbols across the configured file-based graphs.

        Used to check how well a dataset's perturbation symbols are represented in
        the graphs this run actually uses. Non-file graph types (prebuilt/large/
        dense/custom) have no gene-symbol edge list to measure and are skipped
        with a warning.

        Returns:
            The gene-symbol set, or ``None`` if none of the configured graphs can
            be measured (coverage is then unknown, not zero).
        """
        genes = set()
        measured = False
        for graph_type in self._configured_graph_types:
            network = self._load_network_df(graph_type)
            if network is None:
                warnings.warn(
                    f"gene-coverage: graph '{graph_type}' has no gene-symbol edge "
                    f"list; skipped in coverage check."
                )
                continue
            measured = True
            genes |= self._network_gene_set(network)
        return genes if measured else None

    def process_graph(
        self,
        network: pd.DataFrame,
        reduce2perts: bool = True,
        reduce2positive: bool = False,
        norm_weights: bool = False,
        mode: str = None,
    ):
        """
        Allows processing the network and converting it to PyG format.

        Args:
            network (pd.DataFrame): The network to process.
            reduce2perts (bool): Whether to reduce the network to only perturbation genes.
            reduce2positive (bool): Whether to reduce the network to only positive weights.
            norm_weights (bool): Whether to normalize the weights to [0,1]. TODO: Integrate other normalization options.
            mode (str): Edge selection, ``"<name>_<arg>"``; see ``parse_edge_mode``.
                "top_N" keeps the N highest-weighted edges per target,
                "threshold_X" those with weight >= X per target,
                "cossim-threshold_P" those with similarity >= P/100,
                "percentile_P" those in the top P percentile.
                Append "-abs" to "cossim-threshold" or "percentile" to
                compare absolute values.
        """
        # Check which column naming convention is used
        if "regulator" in network.columns and "target" in network.columns:
            source_col = "regulator"
            target_col = "target"
        elif "source" in network.columns and "target" in network.columns:
            source_col = "source"
            target_col = "target"
        elif "gene1" in network.columns and "gene2" in network.columns:
            source_col = "gene1"
            target_col = "gene2"
        else:
            raise ValueError(
                "Network must have either regulator/target or gene1/gene2 columns"
            )

        # Check and rename similarity column if it exists
        if "similarity" in network.columns:
            network = network.rename(columns={"similarity": "weight"})

        # Check and rename importance column if it exists
        if "importance" in network.columns:
            network = network.rename(columns={"importance": "weight"})

        # Rename columns to standard format
        if source_col != "regulator":
            network = network.rename(
                columns={source_col: "regulator", target_col: "target"}
            )

        # Reduce to edges between perturbation genes
        if reduce2perts:
            network["regulator"] = network["regulator"].map(self.pert2id)
            network["target"] = network["target"].map(self.pert2id)
            network = network.dropna()
            pert2id = self.pert2id
        else:
            all_genes = set(network["regulator"]).union(set(network["target"]))
            delta_genes = all_genes.difference(set(self.pert2id.keys()))
            delta_genes = delta_genes.difference({""})
            pert2id = self.pert2id.copy()
            for idx, g in enumerate(delta_genes):
                pert2id[g] = max(self.pert2id.values()) + idx + 1

            network["regulator"] = network["regulator"].map(pert2id)
            network["target"] = network["target"].map(pert2id)
            network = network.dropna()

        # Reduce to positive weights only
        if reduce2positive:
            network = network[network["weight"] > 0]
            network = network.reset_index(drop=True)

        # Normalize the weights to [0,1]. abs() because similarity networks can
        # carry negative weights, which would otherwise flip sign here.
        if norm_weights:
            network["weight"] = abs(network["weight"].transform(lambda x: x / x.max()))

        # Determine the mode of edge selection
        mode, arg = parse_edge_mode(mode)

        # Per target gene, only keep n edges with the highest weights
        if mode is None:
            pass

        elif mode == "top":
            network = (
                network.groupby("target")
                .apply(lambda x: x.nlargest(arg, ["weight"]))
                .reset_index(drop=True)
            )

        # Per target gene, only keep edges with weights above a certain threshold; be carful when also using `norm_weights`
        elif mode == "threshold":
            network = (
                network.groupby("target")
                .apply(lambda x: x[x["weight"] >= arg])
                .reset_index(drop=True)
            )

        # Per target gene, only use edges with cosine similarity above a certain threshold
        elif "cossim-threshold" in mode:
            threshold = cossim_threshold(arg)

            # Filter based on absolute threshold
            if "abs" in mode:
                network = network[network["weight"].abs() >= threshold]
            else:
                network = network[network["weight"] >= threshold]

            network = network.reset_index(drop=True)

        # Per target gene, only use edges with a cosine similarity in the specified percentile of absolute values
        elif "percentile" in mode:
            # Calculate threshold value based on absolute similarities if desired
            if "abs" in mode:
                threshold = np.percentile(network["weight"].abs(), arg)
                network = network[network["weight"].abs() >= threshold]
            else:
                threshold = np.percentile(network["weight"], arg)
                network = network[network["weight"] >= threshold]

            network = network.reset_index(drop=True)

        # Package the graph into PyG format
        edge_index = torch.tensor(
            [network["regulator"].to_numpy(), network["target"].to_numpy()],
            dtype=torch.long,
        )
        edge_weight = torch.tensor(network["weight"].to_numpy(), dtype=torch.float)

        return edge_index, edge_weight, pert2id

    def process_large_network(self, file_path, chunk_size=1_000_000, **graph_args):
        """
        Process large network file in chunks to compute absolute similarities

        Args:
            file_path (str): Path to the pickle file containing the network data
            chunk_size (int): Size of chunks to process at a time
            **graph_args: Additional arguments to pass to process_graph
        """
        processed_chunks = []
        total_rows = 0

        mode = graph_args.pop("mode", None)

        if mode is not None and "/" in mode:
            # "a/b": a filters the chunks as they are read, b is handed to
            # process_graph for the assembled network.
            mode, mode_post = mode.split("/")
            graph_args["mode"] = mode_post
        mode, arg = parse_edge_mode(mode)
        if mode is not None and edge_mode_base(mode) not in CHUNKED_MODES:
            raise ValueError(
                f"Edge mode {mode!r} cannot be applied while reading in chunks; "
                f"available here: {list(CHUNKED_MODES)}. Write it after one of "
                f'those, as "<chunked_mode>/{mode}_<arg>", to filter the chunks '
                "first and apply this mode to the assembled network."
            )

        # For percentile mode, we need to first calculate the global threshold
        if mode is not None and "percentile" in mode:
            # First pass to calculate the absolute similarity threshold
            similarities = []
            for chunk in read_pickle_in_chunks(file_path, chunk_size=chunk_size):
                if "abs" in mode:
                    similarities.extend(chunk["similarity"].abs().tolist())
                else:
                    similarities.extend(chunk["similarity"].tolist())

            # Calculate the percentile threshold
            threshold = np.percentile(similarities, arg)
            del similarities

        for chunk_idx, chunk in enumerate(
            read_pickle_in_chunks(file_path, chunk_size=chunk_size)
        ):
            # Apply early filtering based on mode
            if mode is None:
                pass

            elif "cossim-threshold" in mode:
                threshold = cossim_threshold(arg)

                if "abs" in mode:
                    chunk = chunk[chunk["similarity"].abs() >= threshold]
                else:
                    chunk = chunk[chunk["similarity"] >= threshold]

            elif "percentile" in mode:
                # Use pre-calculated threshold for filtering
                if "abs" in mode:
                    chunk = chunk[chunk["similarity"].abs() >= threshold]
                else:
                    chunk = chunk[chunk["similarity"] >= threshold]

            elif mode == "top":
                # First pass to collect all weights for each target
                target_weights = defaultdict(list)
                for chunk in read_pickle_in_chunks(file_path, chunk_size=chunk_size):
                    for target, group in chunk.groupby("gene2"):
                        target_weights[target].extend(
                            list(zip(group.index, group["similarity"]))
                        )

                # Calculate thresholds for each target
                target_thresholds = {}
                for target, weights in target_weights.items():
                    if len(weights) > arg:
                        # Sort by weight and get the threshold for the Nth highest weight
                        sorted_weights = sorted(
                            weights, key=lambda x: abs(x[1]), reverse=True
                        )
                        threshold = abs(sorted_weights[arg - 1][1])
                        target_thresholds[target] = threshold
                    else:
                        # If we have fewer entries than arg, keep all of them
                        target_thresholds[target] = 0
                del target_weights

                # Second pass to filter chunks based on thresholds
                for chunk_idx, chunk in enumerate(
                    read_pickle_in_chunks(file_path, chunk_size=chunk_size)
                ):
                    # Filter rows where weight is >= threshold for that target
                    chunk = chunk[
                        chunk.apply(
                            lambda row: abs(row["similarity"])
                            >= target_thresholds[row["gene2"]],
                            axis=1,
                        )
                    ]

            if len(chunk) > 0:
                processed_chunks.append(chunk)
                total_rows += len(chunk)
                print(f"Processed chunk {chunk_idx + 1}, total rows: {total_rows:,}")

        if not processed_chunks:
            raise ValueError(
                "No data remained after filtering. Consider adjusting the threshold."
            )

        network = pd.concat(processed_chunks, ignore_index=True)

        # Process the final graph using the existing process_graph method
        return self.process_graph(network, **graph_args)

    def downsample_graph(
        self,
        graph: Tuple[torch.Tensor, torch.Tensor],
        p_downsample: float = 1.0,
        seed_downsample: int = None,
    ):
        """
        Downsample the graph to a random fraction of the original edges.

        Args:
            graph (Tuple[torch.Tensor, torch.Tensor, num_nodes]): The graph (edge_indes, edge_weight & num_nodes) to downsample.
            p_downsample (float): The fraction of edges to keep.
            seed_downsample (int): The seed for the downsample operation.
        """
        edge_index, edge_weight, pert2id = graph

        n = len(edge_weight)
        n_downsample = int(p_downsample * n)

        perm = list(range(n))
        if seed_downsample is not None:
            random.seed(seed_downsample)
        random.shuffle(perm)

        edge_index = edge_index[:, perm]
        edge_weight = edge_weight[perm]

        edge_index = edge_index[:, :n_downsample]
        edge_weight = edge_weight[:n_downsample]

        return edge_index, edge_weight, pert2id

    def random_rewire(
        self,
        graph: Tuple[torch.Tensor, torch.Tensor],
        p_rewire_src: float = 0.0,
        p_rewire_tgt: float = 0.0,
        random_seed: int = None,
    ):
        """
        Rewire each edge with a given probability.

        Args:
            graph (Tuple[torch.Tensor, torch.Tensor, num_nodes]): The graph (edge_indes, edge_weight & num_nodes) to rewire.
            p_rewire (float): The chance of each edge to randomly get rewired.
            random_seed (int): The seed for the rewiring operation.
        """
        edge_index, edge_weight, pert2id = graph

        num_edges = edge_index.size(1)
        if random_seed is not None:
            random_gen = random.Random(random_seed)
        else:
            random_gen = random.Random()
        for i in range(num_edges):
            if random_gen.random() < p_rewire_src:
                new_source = random_gen.randint(0, len(pert2id) - 1)
                edge_index[0, i] = new_source
            if random_gen.random() < p_rewire_tgt:
                new_target = random_gen.randint(0, len(pert2id) - 1)
                edge_index[1, i] = new_target

        return edge_index, edge_weight, pert2id

    def create_node_feat(
        self, feat_type: str = "kaiming_normal", missing="kaiming_normal"
    ):
        """ """
        if feat_type == "random":
            # Generate random embeddings for each perturbation
            # Here, we assume a default embedding dimension of 128.
            dim = 128
            pert2emb = embedding_df_to_pert_dict(random_embedding(dim))
        elif feat_type == "kaiming_normal":
            # Generate embeddings using Kaiming normal initialisation.
            # Default embedding dimension is set to 128.
            dim = 128
            pert2emb = embedding_df_to_pert_dict(kaiming_embedding(dim))

        else:
            raise ValueError("Invalid node feature type")

        return fill_missing_perts(
            pert2emb, all_perts=self.all_perts, mode="kaiming_normal"
        )

    def get_combined_edges(
        self, kg_list: List[str] = None, device: str = "cpu", unique: bool = True
    ) -> Tuple[torch.Tensor, Dict[str, int]]:
        """
        Extract and combine edge indices from selected graphs.

        Args:
            kg_list: List of graph names to include. If None, uses all graphs.
            device: Device to place tensors on.
            unique: Whether to deduplicate edges across graphs.

        Returns:
            Tuple of (combined_edge_index, pert2id) where:
                - combined_edge_index: torch.Tensor of shape (2, num_edges)
                - pert2id: dict mapping perturbation names to IDs
        """
        # Get pert2id from first graph (should be consistent across graphs)
        _, _, pert2id = next(iter(self.graph_dict.values()))

        # Collect edge indices from selected graphs
        all_edge_indices = []
        for name, G in self.graph_dict.items():
            if kg_list is not None and name not in kg_list:
                continue
            G_edge_index, G_edge_weight, _ = G
            G_edge_index = G_edge_index.to(device, dtype=torch.long)
            all_edge_indices.append(G_edge_index)

        # Combine edges
        if len(all_edge_indices) == 0:
            raise ValueError(f"No graphs found matching kg_list={kg_list}")

        edge_index = torch.cat(all_edge_indices, dim=1)

        if unique:
            edge_index = torch.unique(edge_index, dim=1)

        return edge_index, pert2id
