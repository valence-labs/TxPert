from typing import Union, List, Tuple, Dict, Any, Optional
import hashlib
import os
import sys
from sklearn.model_selection import KFold
import torch
import numpy as np
import scanpy as sc
import pandas as pd
import lightning as L
from torch.utils.data import Dataset, DataLoader

from pathlib import Path
import joblib
from scipy.sparse import csr_matrix, issparse, hstack
from loguru import logger

# TODO, refactor to use cs after merge
import gspp.constants as cs

from gspp.constants import (
    CONTROL,
    CELL_TYPE,
    CONDITION_NAME,
    CONDITION,
    DOSE,
    CONTROL_LABEL,
    BATCH,
    PREPROCESSED_DIR,
    CACHE_DIR,
)

from gspp.data.data_utils import (
    collate_fn,
    calculate_de_for_eval,
    normalize_and_log_transform,
    split_pert_targets,
    canonicalize_condition,
)
from gspp.data.generic import read_generic_datasets, normalize_escaper_filter

# Below this many conditions a per-subgroup metric is too noisy to read.
MIN_SUBGROUP_CONDITIONS = 5

logger.remove()
logger.add(sys.stdout, level="INFO")


DATASOURCES = ("generic", "preprocessed")
# Present in adata.uns once DE statistics for evaluation have been computed.
DE_UNS_KEY = "rank_genes_groups_cov_all"


def _get_id2pert():
    id2pert = pd.read_csv(
        cs.DATA_DIR / "gears_gene_set.csv",
        index_col=0,
    ).to_dict()["0"]
    return id2pert


class PertDataModule(L.LightningDataModule):
    """
    Datamodule for the perturbation prediction task. This datamodule loads the perturbation data and control data.

    Args:
        batch_size (int): Batch size for the dataloader
        match_cntr (bool): Whether to match the control based on the batch
        cache_dir (str): Directory where the processed data is stored
        xtraining_strategy (str): Default to "train_together_implicit" for single cell type
        train_cell_types (List or str): List of cell types to train on
        test_cell_type (str): Cell type to test on
        combine_strategy (str): How to combine datasets
        gene_prior (List): List of genes to include in the dataset (relevant when added data does not fully intersect with public data)
        hvg_number (int): Number of highly variable genes to use
        target_sum (int): Target sum for normalization
        min_cells (int): Minimum number of cells for a perturbation to be included
        min_de_genes (int): Minimum number of DE genes for a perturbation to be included
        num_additional_cell_types (int): Number of additional cell types added to training data
        embed_cntr (bool): Whether to embed control samples
        test_split (int): Test split index for k-fold cross
        use_cache (bool): Whether to use cache
        debug (bool): Whether to run in debug mode
        n_jobs_preprocessing (int): Number of processes when preprocessing
        datasource (str): "generic" (explicit h5ad files via ``data_paths``) or
            "preprocessed" (one ready-to-use h5ad, e.g. the released TxPert data)
        data_paths (List[str]): h5ad files to load (generic, preprocessed)
        split_path (str): Fixed split: a joblib file holding (condition_group, subgroup),
            or a directory with train_test_split.pkl and subgroup.pkl. Optional for
            generic, required for preprocessed
        escaper_filter (str or None): Drop perturbed cells whose target gene did not
            respond: "knockdown", "overexpression", or None (off) (generic)
        combo_gene_test_fraction (float): Datasets with combinations only: the
            fraction of genes held out of training entirely. Sets the size of the
            unseen_single, combo_seen0 and combo_seen1 subgroups, and most of the
            test set. Not ``test_size``: holding out a gene removes every condition
            that names it, so a quarter of the genes is over half the conditions.
        combo_test_fraction (float): Datasets with combinations only: the fraction
            of the combinations whose genes all stay in training that is held out.
            Sets the size of combo_seen2 and leaves unseen_single alone. A
            combination held out this way is reported as combo_seen2 unless
            holding it out took away a gene's last appearance in training, in
            which case it is reported as what it then is (combo_seen1/0).
    """

    def __init__(
        self,
        batch_size: int = 64,
        match_cntr: bool = False,
        avg_cntr: bool = False,
        cache_dir: Union[str, Path] = CACHE_DIR,
        xtraining_strategy: str = "train_together_explicit",
        train_cell_types: Union[str, List[str]] = None,
        val_cell_type: Union[str, None] = None,
        test_cell_type: Union[str, None] = None,
        combine_strategy: str = "intersect",
        gene_prior: List[str] = None,
        hvg_number: int = 5000,
        target_sum: int = 4000,
        min_cells: int = 25,
        min_de_genes: int = 50,
        num_additional_cell_types: int = 0,
        embed_cntr: bool = True,
        test_split: int = 0,
        use_cache: bool = True,
        debug: bool = False,
        n_jobs_preprocessing: int = 1,
        obsm_key: str = cs.ObsmKey.RAW,
        use_validation: bool = False,
        datasource: str = "generic",
        data_paths: List[str] = None,
        split_path: str = None,
        escaper_filter: Optional[str] = "knockdown",
        combo_gene_test_fraction: float = 1 / 6,
        combo_test_fraction: float = 0.25,
    ):
        """Initialize the PertDataModule with various parameters."""
        super().__init__()

        self.batch_size = batch_size
        self.gene_prior = gene_prior
        self.test_split = test_split
        self.combo_gene_test_fraction = combo_gene_test_fraction
        self.combo_test_fraction = combo_test_fraction
        self.debug = debug
        self.use_validation = use_validation

        #!TODO re think gene set we want to include, right now this is a hard coded gene set
        # Note: id2pert and pert2id are initialized in _initialize_gene_sets() called at end of __init__

        self.cache_dir = cache_dir
        self.xtraining_strategy = xtraining_strategy
        self.train_cell_types = train_cell_types
        self.val_cell_type = val_cell_type
        self.test_cell_type = test_cell_type
        if datasource not in DATASOURCES:
            raise ValueError(f"datasource must be one of {DATASOURCES}, got {datasource!r}")
        self.datasource = datasource
        self.data_paths = data_paths
        self.split_path = split_path
        self.escaper_filter = normalize_escaper_filter(escaper_filter)

        self.combine_strategy = combine_strategy
        self.gene_prior = gene_prior
        self.hvg_number = hvg_number
        self.target_sum = target_sum
        self.min_cells = min_cells
        self.min_de_genes = min_de_genes
        self.num_additional_cell_types = num_additional_cell_types
        self.embed_cntr = embed_cntr
        self.test_split = test_split
        self.use_cache = use_cache
        self.debug = debug
        self.obsm_key = obsm_key
        self.n_jobs_preprocessing = n_jobs_preprocessing
        self.match_cntr = match_cntr
        self.avg_cntr = avg_cntr

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.data_prepared = False
        self._splits_ready = False
        self._initialize_gene_sets()
        self._validate_and_set_cell_types()

    def _validate_and_set_cell_types(self) -> None:
        """Validate the explicit data paths and cell-type labels."""
        ds = self.datasource
        if not self.data_paths:
            raise ValueError(
                f"datasource='{ds}' requires data_paths (explicit h5ad paths)."
            )
        if ds == "preprocessed":
            if len(self.data_paths) != 1:
                raise ValueError(
                    "datasource='preprocessed' takes exactly one h5ad in data_paths."
                )
            if self.split_path is None:
                raise ValueError("datasource='preprocessed' requires split_path.")
        if self.test_cell_type is None:
            raise ValueError(f"datasource='{ds}' requires test_cell_type.")
        if not self.train_cell_types:
            raise ValueError(f"datasource='{ds}' requires train_cell_types.")
        if isinstance(self.train_cell_types, str):
            if self.train_cell_types == "all":
                raise ValueError(
                    f"datasource='{ds}' requires an explicit train_cell_types "
                    "list, not 'all'."
                )
            self.train_cell_types = [self.train_cell_types]
        self.train_cell_types = sorted(self.train_cell_types, reverse=True)
        self.total_cell_types = set(self.train_cell_types) | {self.test_cell_type}

    def _initialize_gene_sets(self) -> None:
        """
        Initialize gene sets for perturbation data.
        """
        # Generic path derives its vocabulary from the user's data (after combine),
        # not the fixed gears/master gene sets. See _derive_generic_gene_sets.
        if self.datasource == "generic":
            self.id2pert, self.pert2id, self.id2gene, self.gene2id = {}, {}, {}, {}
            return

        id2gene = dict(
            zip(
                (_df := pd.read_csv(cs.DATA_DIR / "master_gene_set_sorted.csv"))[
                    "gene_id"
                ],
                _df["gene_name"],
            )
        )

        id2pert = pd.read_csv(
            cs.DATA_DIR / "gears_gene_set.csv",
            index_col=0,
        ).to_dict()["0"]

        if self.embed_cntr:
            id2pert.update({-1: CONTROL_LABEL})

        self.id2pert = {k: v for k, v in id2pert.items()}
        self.pert2id = {v: k for k, v in id2pert.items()}

        self.id2gene = {k: v for k, v in id2gene.items()}
        self.gene2id = {v: k for k, v in id2gene.items()}

    def _derive_generic_gene_sets(self) -> None:
        """
        Derive the perturbation/gene vocabulary from the data.

        The perturbation vocabulary (pert2id) is the set of gene symbols perturbed
        in the combined data. These ids index the model's perturbation embedding
        and the knowledge-graph nodes; graph coverage of these symbols is checked
        in ``main.py``. Control gets id -1 when ``embed_cntr``.
        """
        perts = set()
        for cond in self.adata.obs[CONDITION].astype(str).unique():
            perts.update(p for p in cond.split("+") if p != CONTROL_LABEL)

        self.id2pert = {i: p for i, p in enumerate(sorted(perts))}
        if self.embed_cntr:
            self.id2pert[-1] = CONTROL_LABEL
        self.pert2id = {v: k for k, v in self.id2pert.items()}

        genes = list(map(str, self.adata.var_names))
        self.id2gene = {i: g for i, g in enumerate(genes)}
        self.gene2id = {g: i for i, g in enumerate(genes)}

    def get_dataset_identifier(self):
        """
        Returns a consistent string identifier for the dataset configuration.
        This can be used for cache paths, checkpoint directories, and other places
        where the dataset configuration needs to be represented as a string.
        """
        if self.datasource == "preprocessed":
            path = Path(self.data_paths[0])
            key = hashlib.sha1(
                f"{path.resolve()}|{Path(self.split_path).resolve()}".encode()
            ).hexdigest()[:12]
            return (
                f"preprocessed_{path.stem}_{self.test_cell_type}_"
                f"{'-'.join(self.train_cell_types)}_{self.xtraining_strategy}_"
                f"{self.obsm_key}_{key}"
            )

        if self.datasource == "generic":
            paths_key = hashlib.sha1(
                "|".join(sorted(map(str, self.data_paths))).encode()
            ).hexdigest()[:12]
            test_val = (
                f"{self.test_cell_type}_{self.val_cell_type}"
                if self.val_cell_type is not None
                else self.test_cell_type
            )
            return (
                f"generic_{test_val}_{'-'.join(sorted(self.train_cell_types))}_"
                f"{self.xtraining_strategy}_"
                f"{self.combine_strategy}_hvg{self.hvg_number}_ts{self.target_sum}_"
                f"mc{self.min_cells}_mdg{self.min_de_genes}_esc{self.escaper_filter}_"
                f"prior-gene-{self.gene_prior is not None}_{self.obsm_key}_{paths_key}"
            )

    def prepare_data(self) -> None:
        self.cache_path = f"{self.cache_dir}/{self.get_dataset_identifier()}"

        if self.data_prepared:
            return

        cache_file = f"{self.cache_path}/combined.h5ad"

        if self.datasource == "preprocessed":
            # Already filtered, normalized and HVG-selected: used as is, not cached.
            logger.info(f"loading preprocessed adata from {self.data_paths[0]}")
            self.adata = sc.read_h5ad(self.data_paths[0])
            if not issparse(self.adata.X):
                self.adata.X = csr_matrix(self.adata.X)  # the datasets expect sparse X
            self._add_cell_type_encoding()

        elif os.path.exists(cache_file) and not self.debug and self.use_cache:
            logger.info(f"adata cached, loading from {cache_file}")
            self.adata = sc.read_h5ad(cache_file)

        else:
            logger.info("adata not cached, loading and processing data")
            self.adata = self._combine_datasets()
            self._add_cell_type_encoding()
            self._save_cache(cache_file)

        # Generic: derive the perturbation/gene vocabulary from the combined data
        # (works for both freshly built and cache-loaded adata) before splitting.
        if self.datasource == "generic":
            self._derive_generic_gene_sets()

        self._split_data()


        self.data_prepared = True

    def _add_cell_type_encoding(self) -> None:
        """Append the one-hot cell type (explicit cross-training) to X / the embedding."""
        embedding = None
        if self.obsm_key != cs.ObsmKey.RAW:
            embedding = self.adata.obsm[self.obsm_key]
        one_hot_headers, one_hot_encoders = self._one_hot_encode()
        self._add_one_hot_FM_embeddings(one_hot_headers, one_hot_encoders, embedding)

    def _one_hot_encode(self) -> Union[None, Tuple[np.ndarray, pd.Index]]:
        """
        One hot encode the cell types.
        """
        one_hot_headers, one_hot_encoders = [], []

        if self.xtraining_strategy == "train_together_explicit":
            ct_one_hot = pd.get_dummies(self.adata.obs[CELL_TYPE], dtype=int)
            for i in range(self.num_additional_cell_types):
                ct_one_hot[f"additional_category_{i}"] = 0
            one_hot_headers.append(ct_one_hot.columns)
            one_hot_encoders.append(ct_one_hot.values)
            logger.info("One hot encoding the cell types")

        return one_hot_headers, one_hot_encoders

    def _add_one_hot_FM_embeddings(
        self,
        one_hot_headers: List[pd.Index],
        one_hot_encoders: List[np.ndarray],
        embedding: np.ndarray,
    ) -> None:
        """
        Append the one hot encoded cell types to the AnnData object.
        """
        if self.xtraining_strategy == "train_together_explicit":
            self.adata = sc.AnnData(
                X=hstack([self.adata.X] + one_hot_encoders).tocsr(),
                obs=self.adata.obs,
                var=pd.concat(
                    [self.adata.var]
                    + [pd.DataFrame(index=header) for header in one_hot_headers]
                ),
                uns=self.adata.uns,
            )
        if (
            self.obsm_key != cs.ObsmKey.RAW
        ):  # TODO, refactor so handling of obsm and var for embeddings are in one spot
            assert (
                embedding is not None
            ), "if this fails, there's a code consistency problem"
            self.adata.obsm[self.obsm_key] = np.hstack([embedding] + one_hot_encoders)

    def _save_cache(self, cache_file: str) -> None:
        """
        Save the processed data to cache.

        Args:
            cache_file (str): Path to the cache file.
        """
        if not self.debug:
            os.makedirs(self.cache_path, exist_ok=True)
            self.adata.write(cache_file)
            logger.info(f"adata saved to {cache_file}")

    def _split_data(self) -> None:
        """
        Split the data into control and treatment datasets.
        """
        self._split_control_data()
        self._process_treatment_data()
        self._set_input_output_dimensions()

    def _split_control_data(self) -> None:
        """
        Split the data into control and treatment datasets.
        """
        # TODO: Needs future fixing
        train_control_mask = (self.adata.obs[CONTROL] == 1) & (
            self.adata.obs[CELL_TYPE].isin(
                self.train_cell_types
                if self.xtraining_strategy == "fine_tuning"
                else self.train_cell_types
                + [self.test_cell_type]
                + [self.val_cell_type]
            )
        )

        self.control_data_train = self.adata[train_control_mask]

        self.control_data_val = (
            self.control_data_train
            if self.val_cell_type is None
            else self.adata[
                (self.adata.obs[CONTROL] == 1)
                & (
                    self.adata.obs[CELL_TYPE] == self.val_cell_type
                )  # TODO: Split by cell type only for genetic perts atm (see above)
            ]
        )

        self.control_data_test = self.adata[
            (self.adata.obs[CONTROL] == 1)
            & (
                self.adata.obs[CELL_TYPE] == self.test_cell_type
            )  # TODO: Split by cell type only for genetic perts atm (see above)
        ]

        self.control_data = self.control_data_test

        self.control_train_condition_names = self.control_data_train.obs[CONDITION_NAME]
        self.control_val_condition_names = (
            None
            if self.val_cell_type is None
            else self.control_data_val.obs[CONDITION_NAME]
        )
        self.control_test_condition_names = self.control_data_test.obs[CONDITION_NAME]

    def _process_treatment_data(self) -> None:
        """
        Process the treatment data by filtering and setting conditions.
        """
        self.treatment_data = self.adata[self.adata.obs[CONTROL] == 0]

        temp_conditions = self.treatment_data.obs[CONDITION].str.split("+").tolist()

        pert_idxs = [
            [self.pert2id[p] for p in item if p in self.pert2id]
            for item in temp_conditions
        ]

        filtered_idx = [
            all(p in self.pert2id for p in item) for item in temp_conditions
        ]

        self.condition_names = self.treatment_data.obs[CONDITION_NAME][filtered_idx]
        filtered_conditions = self.treatment_data.obs[CONDITION][
            ~np.array(filtered_idx)
        ].unique()
        self.treatment_data = self.treatment_data[filtered_idx]
        self.conditions = pd.Series(pert_idxs)[filtered_idx]
        self.conditions.index = self.treatment_data.obs.index

        logger.info(
            f"Filtered out the following perturbations: {filtered_conditions}"
        )

    def _set_input_output_dimensions(self) -> None:
        """
        Set the input and output dimensions for the data.
        """
        # used to set dimensions (with our without cell type onehot encoding)
        self.cell_types = np.unique(self.adata.obs[CELL_TYPE])
        self.number_of_cell_types = len(self.cell_types)

        dim_adjustment = (
            self.number_of_cell_types
            if "train_together_explicit" == self.xtraining_strategy
            else 0
        )

        self.adata_output_dim = self.adata.X.shape[1] - dim_adjustment

        if self.obsm_key != cs.ObsmKey.RAW:
            self.input_dim = self.adata.obsm[self.obsm_key].shape[1]
            self.output_dim = self.adata.obsm[self.obsm_key].shape[1] - dim_adjustment
        else:
            self.input_dim = self.adata.X.shape[1]
            self.output_dim = self.adata.X.shape[1] - dim_adjustment

        logger.info(f"adata_output_dim :  {self.adata_output_dim}")

        self.adata = self.adata[:, : self.adata_output_dim].to_memory()

    def _combine_datasets(self) -> sc.AnnData:
        """
        Combine datasets based on the specified strategy.
        """
        test_adata, val_adata, adatas = self._generic_adata_reading_processing()
        adata = self._combine_with_method(test_adata, val_adata, adatas)

        if self.gene_prior is not None:
            common_genes_with_prior = adata.var_names.intersection(self.gene_prior)
            if len(common_genes_with_prior) == 0:
                raise ValueError(
                    f"No overlap between gene_prior ({len(self.gene_prior)} genes) "
                    f"and adata genes ({len(adata.var_names)} genes). "
                    f"Cannot filter to zero genes."
                )
            adata = adata[:, common_genes_with_prior].copy()

        adata.var_names = adata.var.index.values
        logger.info(f"Only {adata.shape[1]} genes are shared between all datasets")

        return adata

    def _combine_with_method(
        self,
        test_adata: sc.AnnData,
        val_adata: sc.AnnData,
        train_adatas: List[sc.AnnData],
    ) -> sc.AnnData:
        """
        Combine datasets using the specified method.
        """

        if self.combine_strategy == "intersect":
            join_type = "inner"
            fill_value = None
        elif self.combine_strategy == "impute_zero":
            join_type = "outer"
            fill_value = 0
        elif self.combine_strategy == "impute_lowest":
            join_type = "outer"
            fill_value = np.nan
        elif self.combine_strategy == "preprocessed":
            join_type = "inner"
            fill_value = None
        else:
            raise ValueError(f"Unknown combine strategy: {self.combine_strategy}")

        train_data = sc.concat(
            train_adatas,
            join=join_type,
            fill_value=fill_value,
            merge="unique",
            uns_merge="unique",
        )
        if self.combine_strategy == "impute_lowest":
            train_data = self._impute_lowest_values(train_data)

        # HVG is selected from the test data when present (multi-cell-line), else
        # from the training data (single-cell-line).
        if test_adata is not None:
            hvg_index = self._get_highly_variable_genes(test_adata)
            test_adata = test_adata[:, hvg_index].copy()
        # In single cell line case test_adata = train adata
        else:
            hvg_index = self._get_highly_variable_genes(train_data)
            test_adata = train_data[:, hvg_index].copy()
            train_adatas = []

        train_adatas.append(test_adata)
        train_adatas.append(val_adata)

        train_adatas = [adata for adata in train_adatas if adata is not None]
        adata = sc.concat(
            train_adatas,
            join=join_type,
            fill_value=fill_value,
            merge="unique",
            uns_merge="unique",
        )

        if self.combine_strategy == "impute_lowest":
            adata = self._impute_lowest_values(adata)

        return adata

    def _impute_lowest_values(self, adata: sc.AnnData) -> sc.AnnData:
        """
        Impute missing values with the lowest values from other cell lines.
        """
        if not issparse(adata.X):
            adata.X = csr_matrix(adata.X)
        adata.X = adata.X.toarray()
        min_values = np.nanmin(adata.X, axis=0)
        adata.X = np.where(
            np.isnan(adata.X), np.broadcast_to(min_values, adata.X.shape), adata.X
        )
        adata.X = csr_matrix(adata.X)
        return adata

    def _generic_adata_reading_processing(
        self,
    ) -> Tuple[sc.AnnData, List[sc.AnnData], pd.Index]:
        """
        Read the explicit files, group cells by cell line, preprocess each
        requested cell line, and return (test, val, train). Single-cell-line runs
        (test_cell_type in train_cell_types) return test_adata=None so HVGs are
        taken from the training data.
        """
        needed = set(self.train_cell_types) | {self.test_cell_type}
        if self.val_cell_type is not None:
            needed.add(self.val_cell_type)

        processed = read_generic_datasets(
            self.data_paths,
            sorted(needed),
            min_cells=self.min_cells,
            min_de_genes=self.min_de_genes,
            target_sum=self.target_sum,
            escaper_filter=self.escaper_filter,
        )

        train_adatas = [processed[ct] for ct in self.train_cell_types]
        test_adata = (
            None
            if self.test_cell_type in self.train_cell_types
            else processed[self.test_cell_type]
        )
        val_adata = (
            None
            if self.val_cell_type is None or self.val_cell_type in self.train_cell_types
            else processed[self.val_cell_type]
        )
        return test_adata, val_adata, train_adatas

    def _get_highly_variable_genes(self, adata: sc.AnnData) -> pd.Index:
        """
        Get highly variable genes from the AnnData object.
        So we can use it later to determine train gene set.

        Args:
            adata (sc.AnnData): The AnnData object.

        Returns:
            pd.Index: The index of highly variable genes.
        """
        temp_adata = adata.copy()
        sc.pp.highly_variable_genes(
            temp_adata, n_top_genes=self.hvg_number, subset=True
        )

        return temp_adata.var.index

    def setup(self, stage: Union[str, None] = None) -> None:
        """
        Setup the data module for different stages (fit, validate, test, fine-tune).

        Args:
            stage (str): The stage to setup (fit, validate, test, fine-tune).
        """
        logger.info(f"Setting up in stage {stage}")

        if stage == "fit" or stage is None:
            self._setup_fit()
        elif stage == "validate":
            self._setup_validate()
        elif stage == "test":
            self._setup_test()
        elif stage == "fine_tune":
            self._setup_fine_tune()

    def _calc_de_mask(self, stage: str) -> pd.Series:
        """
        Calculate differentially expressed genes mask for evaluation.

        Args:
            stage (str): The stage to calculate DE mask for.

        Returns:
            pd.Series: The differentially expressed genes
        """
        test_de_mask = self.adata.obs[CELL_TYPE] == self.test_cell_type

        if stage == "fit":
            train_cell_type_de_mask = self.adata.obs[CELL_TYPE].isin(
                self.train_cell_types
            )

            train_de_mask = (
                self.adata.obs[CONDITION].isin(self.condition_group["train"]).values
            ) & train_cell_type_de_mask

            val_cell_type_de_mask = (
                self.adata.obs[CELL_TYPE] == self.val_cell_type
                if self.val_cell_type is not None
                else train_cell_type_de_mask
            )

            val_de_mask = (
                self.adata.obs[CONDITION].isin(self.condition_group["val"]).values
            ) & val_cell_type_de_mask

            return (test_de_mask) | (train_de_mask) | (val_de_mask)
        elif stage == "test":
            return test_de_mask

    def _setup_fit(self) -> None:
        """
        Setup the data module for the fit stage.
        """
        logger.warning(
            f"unique conditions at _setup_fit: {self.treatment_data.obs[CONDITION].unique()}"
        )
        self._prepare_splits()
        self._create_datasets()

        cache_file = f"{self.cache_path}/de_adata_fit.h5ad"

        de_mask = self._calc_de_mask("fit")
        de_adata = self._load_or_calculate_de_adata(cache_file, de_mask)
        self.adata.uns.update(de_adata.uns)

    def _prepare_splits(self) -> None:
        """
        Set the cell-type masks and the condition split (train/val/test).

        Called by every stage, so test/predict with a checkpoint works without a
        preceding fit. The split itself is resolved once.
        """
        self.train_cell_type_mask = self.treatment_data.obs[CELL_TYPE].isin(
            self.train_cell_types
        )

        self.val_cell_type_mask = (
            (self.treatment_data.obs[CELL_TYPE] == self.val_cell_type)
            if self.val_cell_type is not None
            else None
        )

        self.test_cell_type_mask = (
            self.treatment_data.obs[CELL_TYPE] == self.test_cell_type
        )

        if self._splits_ready:
            return
        if self.split_path is not None:
            self.condition_group, self.subgroup = self._load_split_path()
        else:
            self.condition_group, self.subgroup = (
                self.get_condition_groups_and_subgroups(
                    all_train_perts=np.unique(
                        self.treatment_data[self.train_cell_type_mask]
                        .obs[CONDITION]
                        .values
                    ),
                    test_perts=np.unique(
                        self.treatment_data[self.test_cell_type_mask]
                        .obs[CONDITION]
                        .values
                    ),
                    val_perts=(
                        None
                        if self.val_cell_type is None
                        else np.unique(
                            self.treatment_data[self.val_cell_type_mask]
                            .obs[CONDITION]
                            .values
                        )
                    ),
                    test_size=0.25,
                    split=self.test_split,
                )
            )
        self._splits_ready = True

    def _load_split_path(self) -> Tuple[Dict[str, List[str]], Dict[str, Any]]:
        """Load (condition_group, subgroup) from ``split_path``: a joblib file holding
        the tuple, or a directory with ``train_test_split.pkl`` and ``subgroup.pkl``."""
        path = Path(self.split_path)
        if path.is_dir():
            condition_group, subgroup = (
                joblib.load(path / "train_test_split.pkl"),
                joblib.load(path / "subgroup.pkl"),
            )
        else:
            condition_group, subgroup = joblib.load(path)
        if self.datasource == "generic":
            # The generic path sorts the targets of a combination, while published
            # splits (the GEARS ones, say) name them in their own order, e.g.
            # "UBASH3B+OSR2". Match them up rather than silently dropping conditions.
            condition_group, subgroup = self._canonicalize_split(
                condition_group, subgroup
            )
        return condition_group, subgroup

    @staticmethod
    def _canonicalize_split(
        condition_group: Dict[str, List[str]], subgroup: Dict[str, Any]
    ) -> Tuple[Dict[str, List[str]], Dict[str, Any]]:
        """Put every condition name of a loaded split in canonical form."""

        def conv(conds):
            named = [canonicalize_condition(c) for c in np.asarray(conds).tolist()]
            return np.array(named) if isinstance(conds, np.ndarray) else named

        condition_group = {k: conv(v) for k, v in condition_group.items()}
        subgroup = {
            key: (
                {name: conv(conds) for name, conds in groups.items()}
                if isinstance(groups, dict)
                else groups
            )
            for key, groups in subgroup.items()
        }
        return condition_group, subgroup

    def _create_datasets(self) -> None:
        """
        Create datasets for training, validation, and testing.
        """
        # Extract train split
        self.train_adata, self.train_conditions, self.train_condition_names = (
            self._extract_data_by_condition("train", self.train_cell_type_mask)
        )
        self.train_data = self._create_dataset(
            self.train_adata,
            self.control_data_train,
            self.train_conditions,
            self.train_condition_names,
            train_cond_names=self.control_train_condition_names,
        )

        # Extract validation split (use train cell types if val_cell_type=None)
        val_cell_type_mask = (
            self.train_cell_type_mask
            if self.val_cell_type is None
            else self.val_cell_type_mask
        )
        self.val_adata, self.val_conditions, self.val_condition_names = (
            self._extract_data_by_condition("val", val_cell_type_mask)
        )
        self.val_data = self._create_dataset(
            self.val_adata,
            self.control_data_val,
            self.val_conditions,
            self.val_condition_names,
        )

        # Extract test split
        self.test_adata, self.test_conditions, self.test_condition_names = (
            self._extract_data_by_condition("test", self.test_cell_type_mask)
        )
        self.test_data = self._create_dataset(
            self.test_adata,
            self.control_data_test,
            self.test_conditions,
            self.test_condition_names,
        )

    def _extract_data_by_condition(
        self,
        condition_key: str,
        cell_type_mask: np.ndarray,
        validate_nonempty: bool = True,
    ) -> Tuple[sc.AnnData, pd.Series, pd.Series]:
        """
        Extract adata, conditions, condition_names for a data split.

        Args:
            condition_key: Which split to extract ("train", "val", "test")
            cell_type_mask: Boolean mask for cell type filtering
            validate_nonempty: If True, raise ValueError if split is empty

        Returns:
            Tuple of (adata, conditions, condition_names) for the split

        Raises:
            ValueError: If split is empty and validate_nonempty=True
        """
        indices = (
            self.treatment_data.obs[CONDITION]
            .isin(self.condition_group[condition_key])
            .values
        ) & cell_type_mask

        if validate_nonempty and indices.sum() == 0:
            raise ValueError(f"{condition_key.capitalize()} split is empty.")

        return (
            self.treatment_data[indices],
            self.conditions[indices],
            self.condition_names[indices],
        )

    def _create_dataset(
        self,
        adata: sc.AnnData,
        control_data: sc.AnnData,
        conditions: pd.Series,
        condition_names: pd.Series,
        train_cond_names: pd.Series = None,
    ) -> "XcelltypePerturbDataset":
        """
        Create XcelltypePerturbDataset with standard parameters.

        Args:
            adata: Perturbation data for this split
            control_data: Control data for this split
            conditions: Perturbation conditions (list of gene IDs)
            condition_names: Full condition names (cell_type_condition_dose)
            train_cond_names: Training condition names (only for train split)

        Returns:
            XcelltypePerturbDataset instance
        """
        return XcelltypePerturbDataset(
            adata,
            control_data,
            conditions,
            condition_names,
            self.device,
            train_cond_names=train_cond_names,
            match_cntr=self.match_cntr,
            avg_cntr=self.avg_cntr,
            obsm_key=self.obsm_key,
        )

    def _setup_validate(self) -> None:
        """
        Setup the data module for the validation stage.
        """
        self._prepare_splits()
        val_cell_type_mask = (
            self.val_cell_type_mask
            if self.val_cell_type_mask is not None
            else self.train_cell_type_mask
        )
        self.val_adata, self.val_conditions, self.val_condition_names = (
            self._extract_data_by_condition("val", val_cell_type_mask)
        )
        self.val_data = self._create_dataset(
            self.val_adata,
            self.control_data_val,
            self.val_conditions,
            self.val_condition_names,
        )

    def _setup_test(self) -> None:
        """
        Setup the data module for the test stage.
        """
        self._prepare_splits()
        self.test_adata, self.test_conditions, self.test_condition_names = (
            self._extract_data_by_condition("test", self.test_cell_type_mask)
        )
        self.test_data = self._create_dataset(
            self.test_adata,
            self.control_data_test,
            self.test_conditions,
            self.test_condition_names,
        )

        cache_file = f"{self.cache_path}/de_adata_test.h5ad"
        mask = self._calc_de_mask("test")
        de_adata = self._load_or_calculate_de_adata(cache_file, mask)
        self.adata.uns.update(de_adata.uns)

    def _setup_fine_tune(self) -> None:
        """
        Setup the data module for the fine-tuning stage.
        """
        self.train_data = XcelltypePerturbDatasetFineTune(
            self.control_data_test,
            self.control_test_condition_names,
            self.device,
        )

    def _load_or_calculate_de_adata(
        self, cache_file: str, mask: pd.Series
    ) -> sc.AnnData:
        """
        Load or calculate differentially expressed genes for evaluation.

        Args:
            cache_file (str): Path to the cache file.
            indices (pd.Series): The indices to use for calculating DE genes.

        Returns:
            sc.AnnData: The differentially expressed genes AnnData object.
        """
        if self.datasource == "preprocessed" and DE_UNS_KEY in self.adata.uns:
            logger.info("using DE statistics shipped with the preprocessed adata")
            return self.adata
        if os.path.exists(cache_file) and not self.debug:
            logger.info(f"de_adata cached, loading from {cache_file}")
            de_adata = sc.read_h5ad(cache_file)
        else:
            de_adata = self.adata[mask]
            de_adata = calculate_de_for_eval(de_adata)
            if not self.debug:
                os.makedirs(os.path.dirname(cache_file), exist_ok=True)
                de_adata.write(cache_file)
                logger.info(f"de_adata saved to {cache_file}")

        return de_adata

    def train_dataloader(self) -> DataLoader:
        """
        Return the DataLoader for training data.
        """
        return DataLoader(
            self.train_data,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            drop_last=True,
        )

    def val_dataloader(self) -> DataLoader:
        """
        Return the DataLoader for validation data.
        """
        return DataLoader(
            self.val_data,
            batch_size=self.batch_size,
            collate_fn=collate_fn,
        )

    def test_dataloader(self) -> DataLoader:
        """
        Return the DataLoader for test data.
        """
        return DataLoader(
            self.test_data,
            batch_size=self.batch_size,
            collate_fn=collate_fn,
        )

    def predict_dataloader(self) -> DataLoader:
        """
        Return the DataLoader for prediction data (same as test).
        """
        return DataLoader(
            self.test_data,
            batch_size=self.batch_size,
            collate_fn=collate_fn,
        )

    def fine_tune_train_dataloader(self) -> DataLoader:
        """
        Return the DataLoader for fine-tuning data.
        """
        return DataLoader(
            self.fine_tune_data,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            drop_last=True,
        )

    def get_all_dataloaders(self) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """
        Return all DataLoaders (train, validation, test).
        """
        return self.train_dataloader(), self.val_dataloader(), self.test_dataloader()

    def get_condition_groups_and_subgroups(
        self,
        all_train_perts: np.ndarray,
        test_perts: np.ndarray,
        val_perts: np.ndarray = None,
        test_size: float = 0.25,  # TODO: Make configurable
        split: int = 0,
        val_unseen_fraction: float = 1.0,
    ) -> Tuple[Dict[str, List[str]], Dict[str, Dict[str, np.ndarray]]]:
        """
        Setup train, val, test for seen & unseen perturbations; note this is in complement to the major reservation of a cell type for testing.

        Args:
            all_train_perts (list): All unique perturbations in the training cell types.
            test_perts (list): All unique perturbations in the test cell type.
            test_size (float, optional): Fraction for test (& val) set. Defaults to 0.25.
            split (int, optional): Split for K-fold cross validation. Defaults to 0.
            val_unseen_fraction (float, optional): Fraction of the validation set reserved for unseen perturbations. Defaults to 1.0.

        Returns:
            dict: Condition groups (train, val, test perturbations), subgroup (which test perturbations are seen/unseen).
        """
        if self._has_combination_perts(all_train_perts, test_perts):
            return self._combo_condition_groups_and_subgroups(
                all_train_perts,
                test_perts,
                test_size,
                split,
                val_unseen_fraction,
                val_perts=val_perts,
            )

        # Split test perturbations into seen and unseen groups
        logger.warning(f"test_perts ({len(test_perts)}): {test_perts}")
        test_seen_perts, test_unseen_perts = self._split_test_perts(
            test_perts, test_size, split
        )

        if val_perts is not None:
            val_seen_perts, val_unseen_perts = self._split_test_perts(
                val_perts, test_size, split
            )

        # Remove unseen test perturbations from training perturbations
        train_perts = np.setdiff1d(all_train_perts, test_unseen_perts)

        # Split validation unseen perturbations from training perturbations
        if val_perts is None:
            val_unseen_perts = self._split_val_unseen_perts(
                train_perts, test_size, val_unseen_fraction
            )

        # Remove validation unseen perturbations from training perturbations
        train_perts = np.setdiff1d(train_perts, val_unseen_perts)

        # Select validation perturbations from training perturbations
        val_perts = self._select_val_perts(
            train_perts, test_size, val_unseen_perts, val_unseen_fraction
        )

        # Add control perturbation to training perturbations
        train_perts = np.append(train_perts, CONTROL_LABEL)
        val_perts = np.append(val_perts, CONTROL_LABEL)

        # Create condition groups for train, validation, and test sets
        condition_groups = {
            "train": list(train_perts),
            "val": list(val_perts),
            "test": list(test_perts),
        }

        test_subgroups = {
            "unseen_cell": test_seen_perts,
            "unseen_cell_pert": test_unseen_perts,
        }

        # Adjust condition groups and subgroups if training and test cell types are the same
        if (
            len(self.train_cell_types) == 1
            and self.train_cell_types[0] == self.test_cell_type
        ):
            condition_groups["test"] = list(test_unseen_perts)
            test_subgroups["unseen_cell"] = []

        return condition_groups, {"test_subgroup": test_subgroups}

    @staticmethod
    def _has_combination_perts(*pert_arrays: np.ndarray) -> bool:
        """
        Whether any condition perturbs more than one gene (e.g. ``"A+B"``).
        """
        return any(
            len(split_pert_targets(cond)) > 1
            for perts in pert_arrays
            for cond in np.asarray(perts).tolist()
        )

    def _combo_condition_groups_and_subgroups(
        self,
        all_train_perts: np.ndarray,
        test_perts: np.ndarray,
        test_size: float,
        split: int,
        val_unseen_fraction: float,
        val_perts: np.ndarray = None,
    ) -> Tuple[Dict[str, List[str]], Dict[str, Dict[str, np.ndarray]]]:
        """
        Split a dataset that contains combinations, holding out whole genes.

        Splitting conditions one by one (as the single-perturbation path does) would
        leak: a held-out combination ``"A+B"`` whose genes are also in training as
        singles is a much easier test case than one whose genes the model has never
        seen. Two things are held out, so that all four GEARS subgroups can occur:
        a fold of the **genes** (nothing in training contains one), and a fold of
        the **combinations** whose genes all remain in training. The test
        conditions are then reported in the GEARS subgroups:

        - ``unseen_single``: a single whose gene is held out,
        - ``combo_seen0`` / ``combo_seen1`` / ``combo_seen2``: a combination, by how
          many of its genes appear in a training condition,
        - ``unseen_cell`` (cross-cell-line runs only): a condition that is in
          training, but not for the test cell line.

        Args:
            all_train_perts: Unique conditions in the training cell types.
            test_perts: Unique conditions in the test cell type.
            test_size: Fraction of genes to hold out.
            split: Which K-fold split of the genes to use.
            val_unseen_fraction: Fraction of validation reserved for unseen conditions.

        Returns:
            The condition groups, and the test subgroups.
        """
        test_genes = np.array(
            sorted({g for c in test_perts for g in split_pert_targets(c)})
        )
        if len(test_genes) < 2:
            raise ValueError(
                f"Need at least 2 perturbed genes to hold one out, got "
                f"{len(test_genes)}: {list(test_genes)}."
            )
        # A fold per requested fraction, but never more folds than genes: a small
        # screen would otherwise fail in KFold with an error about sample counts
        # rather than about the setting that caused it.
        n_gene_folds = min(
            int(round(1 / self.combo_gene_test_fraction)), len(test_genes)
        )
        if n_gene_folds < int(round(1 / self.combo_gene_test_fraction)):
            logger.warning(
                f"Only {len(test_genes)} perturbed genes, so holding out 1/"
                f"{n_gene_folds} of them rather than the "
                f"{self.combo_gene_test_fraction} asked for by "
                "datamodule.combo_gene_test_fraction."
            )
        # Each fold count is independent, so each index wraps within its own.
        _, held_out_idx = list(
            KFold(n_splits=n_gene_folds, shuffle=True, random_state=42).split(
                test_genes
            )
        )[split % n_gene_folds]
        held_out_genes = set(test_genes[held_out_idx].tolist())

        def has_held_out_gene(cond: str) -> bool:
            return bool(set(split_pert_targets(cond)) & held_out_genes)

        # Hold out a fold of the combinations whose genes all stay in training:
        # without these, "both genes seen" (combo_seen2) could never occur, since
        # every other test condition contains a gene training never sees.
        seen_gene_combos = np.array(
            sorted(
                c
                for c in test_perts
                if len(split_pert_targets(c)) > 1 and not has_held_out_gene(c)
            )
        )
        held_out_combos = set()
        n_combo_folds = int(round(1 / self.combo_test_fraction))
        if len(seen_gene_combos) >= n_combo_folds:
            _, combo_idx = list(
                KFold(
                    n_splits=n_combo_folds, shuffle=True, random_state=42
                ).split(seen_gene_combos)
            )[split % n_combo_folds]
            held_out_combos = set(seen_gene_combos[combo_idx].tolist())

        def is_held_out(cond: str) -> bool:
            return has_held_out_gene(cond) or cond in held_out_combos

        # Training sees no held-out gene, in any condition, and none of the
        # held-out combinations.
        train_perts = np.array(
            [c for c in all_train_perts if not is_held_out(c) and c != CONTROL_LABEL]
        )

        if val_perts is None:
            # No validation cell line: carve validation out of the training
            # conditions, as the single-perturbation path does.
            val_unseen_perts = (
                self._split_val_unseen_perts(
                    train_perts, test_size, val_unseen_fraction
                )
                if len(train_perts)
                else np.array([])
            )
            val_pool = train_perts
        else:
            # An explicit validation cell line: validation conditions come from
            # it. Its held-out conditions are the unseen ones -- training never
            # sees them -- and the rest are the pool the seen ones are drawn
            # from.
            val_candidates = np.array([c for c in val_perts if c != CONTROL_LABEL])
            val_unseen_perts = np.array(
                [c for c in val_candidates if is_held_out(c)]
            )
            val_pool = np.array([c for c in val_candidates if not is_held_out(c)])
        train_perts = np.setdiff1d(train_perts, val_unseen_perts)
        val_perts = self._select_val_perts(
            val_pool, test_size, val_unseen_perts, val_unseen_fraction
        )
        # "Seen" means seen in training: a gene left only in validation does not
        # count, so this is computed after the validation conditions are removed.
        seen_genes = {g for c in train_perts for g in split_pert_targets(c)}

        same_cell_line = (
            len(self.train_cell_types) == 1
            and self.train_cell_types[0] == self.test_cell_type
        )
        test_group = [c for c in test_perts if is_held_out(c) or not same_cell_line]

        subgroups = {
            "unseen_single": [],
            "combo_seen0": [],
            "combo_seen1": [],
            "combo_seen2": [],
        }
        if not same_cell_line:
            subgroups["unseen_cell"] = []
        # "unseen_cell" means the condition itself was trained on, just not for
        # this cell line, so it is decided by the final training conditions --
        # not by "was not randomly held out". A condition can also be absent
        # from training because it went to validation, or because it only ever
        # occurs in the test cell line; those are classified by their genes.
        trained_conditions = set(np.asarray(train_perts).tolist())
        for cond in test_group:
            targets = split_pert_targets(cond)
            if cond in trained_conditions:
                # Only reachable for a cross-cell-line run: known condition, new line.
                subgroups["unseen_cell"].append(cond)
            elif len(targets) > 1:
                n_seen = min(sum(t in seen_genes for t in targets), 2)
                subgroups[f"combo_seen{n_seen}"].append(cond)
            else:
                subgroups["unseen_single"].append(cond)

        for name, conds in subgroups.items():
            logger.info(f"test subgroup {name}: {len(conds)} conditions")
        thin = [n for n, c in subgroups.items() if len(c) < MIN_SUBGROUP_CONDITIONS]
        if thin:
            logger.warning(
                f"test subgroups with fewer than {MIN_SUBGROUP_CONDITIONS} conditions: "
                f"{thin}. Their metrics will be noisy. combo_seen0 needs both genes of "
                "a combination held out, so raise datamodule.combo_gene_test_fraction "
                "for it; combo_seen2 is set by datamodule.combo_test_fraction."
            )

        condition_groups = {
            "train": list(np.append(train_perts, CONTROL_LABEL)),
            "val": list(np.append(val_perts, CONTROL_LABEL)),
            "test": list(test_group),
        }
        return condition_groups, {
            "test_subgroup": {k: np.array(v) for k, v in subgroups.items()}
        }

    def _split_test_perts(
        self, test_perts: np.ndarray, test_size: float, split: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Split test perturbations into seen and unseen groups.

        Args:
            test_perts (np.ndarray): All unique perturbations in the test cell type.
            test_size (float): Fraction for test set.
            split (int): Split for K-fold cross validation.

        Returns:
            Tuple[np.ndarray, np.ndarray]: Seen and unseen test perturbations.
        """
        kf = KFold(n_splits=int(1 / test_size), shuffle=True, random_state=42)
        test_seen_perts_idx, test_unseen_perts_idx = list(kf.split(test_perts))[split]
        return test_perts[test_seen_perts_idx], test_perts[test_unseen_perts_idx]

    def _split_val_unseen_perts(
        self, train_perts: np.ndarray, test_size: float, val_unseen_fraction: float
    ) -> np.ndarray:
        """
        Split validation unseen perturbations from training perturbations.

        Args:
            train_perts (np.ndarray): All unique perturbations in the training cell types.
            test_size (float): Fraction for test set.
            val_unseen_fraction (float): Fraction of the validation set reserved for unseen perturbations.

        Returns:
            np.ndarray: Validation unseen perturbations.
        """
        val_unseen_size = test_size * val_unseen_fraction
        kfv = KFold(n_splits=int(1 / val_unseen_size), shuffle=True, random_state=23)
        _, val_unseen_perts_idx = list(kfv.split(train_perts))[0]

        return train_perts[val_unseen_perts_idx]

    def _select_val_perts(
        self,
        train_perts: np.ndarray,
        test_size: float,
        val_unseen_perts: np.ndarray,
        val_unseen_fraction: float,
    ) -> np.ndarray:
        """
        Select validation perturbations from training perturbations.

        Args:
            train_perts (np.ndarray): All unique perturbations in the training cell types.
            test_size (float): Fraction for test set.
            val_unseen_perts (np.ndarray): Validation unseen perturbations.

        Returns:
            np.ndarray: Validation perturbations.
        """
        val_seen_size = test_size * (1 - val_unseen_fraction)
        val_perts_seen = np.random.RandomState(42).choice(
            train_perts, int(len(train_perts) * val_seen_size), replace=False
        )
        return np.append(val_perts_seen, val_unseen_perts)


class XcelltypePerturbDataset(Dataset):
    def __init__(
        self,
        adata: sc.AnnData,
        control_data: sc.AnnData,
        pert_conditions: pd.Series,
        condition_names: pd.Series,
        device: str = "cuda",
        train_cond_names: pd.Series = None,
        match_cntr: bool = False,
        avg_cntr: bool = False,
        obsm_key: str = cs.ObsmKey.RAW,
    ):
        """
        Dataset for perturbation data.

        Args:
            adata (AnnData): The perturbation data
            control_data (AnnData): The control data
            pert_conditions (pd.Series): The perturbation conditions
            condition_names (pd.Series): The condition names
            device (str): The device to use
            train_cond_names (pd.Series): The condition names for the control data
            match_cntr (bool): Whether to match the control based on the batch
        """
        self.obsm_key = obsm_key

        self.device = device
        self.match_cntr = match_cntr
        self.avg_cntr = avg_cntr

        self.control_data_raw_X = self._to_tensor(control_data.X)
        # TODO, this precludes using both X, and an embedding, but simple first; maybe make flexible
        self.pert_data = self._to_tensor(adata.X)
        if self.obsm_key == cs.ObsmKey.RAW:
            self.control_data = self._to_tensor(control_data.X)
        else:
            self.control_data = self._to_tensor(control_data.obsm[obsm_key])

        self.pert_conditions = pert_conditions
        self.condition_names = condition_names

        self.index = adata.obs.index.to_series()
        self.control_index = control_data.obs.index.to_series()

        self.treatment_cell_types = adata.obs[CELL_TYPE]
        self.treatment_cell_batches = adata.obs[BATCH]

        self.control_cell_types = control_data.obs[CELL_TYPE]
        self.control_cell_batches = control_data.obs[BATCH]


        self._initialize_all_treatment_data()
        self._initialize_control_data(train_cond_names, adata, control_data)


    def _to_tensor(self, data: csr_matrix) -> torch.Tensor:
        """
        Convert sparse matrix to tensor.

        Args:
            data (csr_matrix): Sparse matrix data.

        Returns:
            torch.Tensor: Tensor data.
        """
        return torch.Tensor(data.toarray()).to(self.device)

    def _initialize_all_treatment_data(self) -> None:
        """
        Initialize all treatment data by combining control and treatment
        """

        self.all_cell_types = pd.concat(
            [self.treatment_cell_types, self.control_cell_types]
        )

        self.all_cell_batches = pd.concat(
            [self.treatment_cell_batches, self.control_cell_batches]
        )


    def _initialize_control_data(
        self, train_cond_names: pd.Series, adata: sc.AnnData, control_data: sc.AnnData
    ) -> None:
        """
        Initialize control data based on the matching mode.

        Args:
            train_cond_names (pd.Series): The condition names for the control data.
            adata (AnnData): The perturbation data.
            control_data (AnnData): The control data.
        """
        # Collect information for control matching
        self.control_ct_indices = {}  # For random matching on cell-type only
        self.control_ct_batch_indices = {}  # For random matching on cell-type & batch

        for ct in np.unique(self.all_cell_types).tolist():
            self.control_ct_batch_indices[ct] = {}

            ct_mask = adata.obs[CELL_TYPE] == ct

            ct_mask_cntr = control_data.obs[CELL_TYPE] == ct
            self.control_ct_indices[ct] = ct_mask_cntr.values.nonzero()[0]

            # TODO: Temporary fix because we add control later to training set
            available_batches = list(
                set(
                    np.unique(adata[ct_mask].obs[BATCH]).tolist()
                    + np.unique(control_data.obs[BATCH]).tolist()
                )
            )

            # Collect indices of control data for each batch
            for batch in available_batches:
                ct_batch_mask_cntr = (control_data.obs[CELL_TYPE] == ct) & (
                    control_data.obs[BATCH] == batch
                )
                self.control_ct_batch_indices[ct][
                    batch
                ] = ct_batch_mask_cntr.values.nonzero()[0]

        # Extend the dataset with training data only if we don't use FM
        if train_cond_names is not None:
            self._extend_with_train_data(train_cond_names)

        self.control_cache = {}

    def _extend_with_train_data(self, train_cond_names: pd.Series) -> None:
        """
        Extend the dataset with training data.

        Args:
            train_cond_names (pd.Series): The condition names for the control data.
        """
        self.pert_data = torch.cat([self.pert_data, self.control_data_raw_X])
        self.pert_conditions = pd.concat(
            [
                self.pert_conditions,
                pd.Series([["ctrl"]] * self.control_data_raw_X.shape[0]),
            ]
        )
        self.condition_names = pd.concat([self.condition_names, train_cond_names])
        self.index = pd.concat([self.index, self.control_index])
        self.treatment_cell_types = self.all_cell_types
        self.treatment_cell_batches = self.all_cell_batches


    def __len__(self) -> int:
        """
        Return the length of the dataset.
        """
        return self.pert_data.shape[0]

    def __getitem__(self, idx: int) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        pd.Series,
        pd.Series,
        pd.Series,
        Union[str, None],
        pd.Series,
    ]:
        """
        Get an item from the dataset at the specified index.

        Args:
            idx (int): The index of the item to retrieve.

        Returns:
            Tuple: Perturbation data, control data, perturbation condition, condition name, index, cell type, experimental batch.
        """
        control = self._get_control_data(idx)
        pert_data = self.pert_data[idx]


        return (
            pert_data,
            control,
            torch.zeros(2),  # placeholder perturbation embedding (unused for genetic perts)
            self.pert_conditions.iloc[idx],
            self.condition_names.iloc[idx],
            "1+1",
            self.index.iloc[idx],
            self.treatment_cell_types.iloc[idx],
            self.treatment_cell_batches.iloc[idx],
        )

    def _get_control_data(self, idx: int) -> torch.Tensor:
        """
        Get control data based on the matching mode.

        Args:
            idx (int): The index of the item to retrieve.

        Returns:
            torch.Tensor: Control data.
        """
        cell_type = self.treatment_cell_types.iloc[idx]
        batch = self.treatment_cell_batches.iloc[idx]
        if self.match_cntr:
            if self.avg_cntr:
                control = self.control_data[
                    self.control_ct_batch_indices[cell_type][batch], :
                ].mean(0)
            else:
                control = self.control_data[
                    np.random.choice(self.control_ct_batch_indices[cell_type][batch])
                ]
        else:
            if self.avg_cntr:
                if cell_type not in self.control_cache.keys():
                    self.control_cache[cell_type] = self.control_data[
                        self.control_ct_indices[cell_type], :
                    ].mean(0)

                control = self.control_cache[cell_type]
            else:
                control = self.control_data[
                    np.random.choice(self.control_ct_indices[cell_type])
                ]
        return control


class XcelltypePerturbDatasetFineTune(Dataset):
    def __init__(
        self, control_data: sc.AnnData, condition_names: pd.Series, device: str = "cuda"
    ):
        """
        Dataset for fine-tuning with control data.

        Args:
            control_data (AnnData): The control data.
            condition_names (pd.Series): The condition names.
            device (str): The device to use.
        """
        self.full_ctrl = torch.Tensor(control_data.X.toarray()).to(device)
        self.pert_condition = pd.Series([[-1]] * self.full_ctrl.shape[0])
        self.condition_names = condition_names
        self.index = control_data.obs.index.to_series()

    def __len__(self) -> int:
        """
        Return the length of the dataset.
        """
        return self.full_ctrl.shape[0]

    def __getitem__(self, idx: int) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        pd.Series,
        pd.Series,
        pd.Series,
        Union[str, None],
        Union[pd.Series, None],
    ]:
        """
        Get an item from the dataset at the specified index.

        Args:
            idx (int): The index of the item to retrieve.

        Returns:
            Tuple: Perturbation data, control data, perturbation condition, condition name, index, cell type, experimental batch.
        """
        return (
            self.full_ctrl[idx],
            self.full_ctrl[idx],
            self.pert_condition.iloc[idx],
            self.condition_names.iloc[idx],
            self.index.iloc[idx],
            None,
            None,
        )
