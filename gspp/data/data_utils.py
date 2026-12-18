"""
Data utilities for perturbation prediction.

Parts of this module are adapted from GEARS:
https://github.com/snap-stanford/GEARS
See function-level docstrings for specific attributions.
"""

from typing import List, Dict, Tuple, Union, Optional
import sys
import warnings
from pathlib import Path
from dataclasses import dataclass

from tqdm import tqdm

import torch
import numpy as np
import scanpy as sc
import pandas as pd
from scipy import sparse
from loguru import logger

from gspp.constants import (
    GENE_NAME,
    CONDITION_NAME,
    CONTROL,
    CONDITION,
    DOSE,
    CELL_TYPE,
    IS_CONTROL,
    BATCH,
    BATCH_RAW,
    CONTROL_LABEL,
    DATA_DIR,
)
from gspp.data.pert_labels import (  # re-exported for existing callers
    canonicalize_condition,
    canonicalize_pert_label,
    split_pert_targets,
)
from gspp.data.pert_handler import create_handler, PerturbationHandler

warnings.filterwarnings("ignore")

logger.remove()
logger.add(sys.stdout, level="INFO")

sc.settings.verbosity = 0


@dataclass
class Payload:
    """
    Dataclass for collate function
    """

    x: torch.Tensor
    control: torch.Tensor
    p: torch.Tensor
    pert_idxs: pd.Series
    pert_cond_names: pd.Series
    pert_dose: pd.Series
    idx: pd.Series
    cell_types: pd.Series
    experimental_batches: pd.Series


def collate_fn(batch) -> Payload:
    """
    Custom collate function for DataLoader

    Args:
        batch: Batch of data

    Returns:
        Payload: Collated data
    """
    (
        x,
        control,
        p,
        pert_idxs,
        pert_cond_names,
        pert_dose,
        idx,
        cell_types,
        experimental_batches,
    ) = zip(*batch)
    return Payload(
        x=torch.stack(x),
        control=torch.stack(control),
        p=torch.stack(p),
        pert_idxs=pert_idxs,
        pert_cond_names=pert_cond_names,
        pert_dose=pert_dose,
        idx=idx,
        cell_types=cell_types,
        experimental_batches=experimental_batches,
    )


def calculate_de_for_eval(adata: sc.AnnData) -> sc.AnnData:
    """
    Calculate DEGs for evaluation

    Args:
        adata: AnnData object

    Returns:
        AnnData: Updated AnnData object with DEGs
    """
    adata = get_DE_genes(adata, skip_calc_de=False)
    adata = get_dropout_non_zero_genes(adata)
    return adata


def get_DE_genes(adata: sc.AnnData, skip_calc_de: bool = False) -> sc.AnnData:
    """
    Get DE genes

    Adapted from GEARS: https://github.com/snap-stanford/GEARS
    Original implementation in gears/data_utils.py

    Args:
        adata: AnnData object
        skip_calc_de: Whether to skip DE calculation

    Returns:
        AnnData: Updated AnnData object with DE genes
    """
    if not skip_calc_de:
        _rank_genes_groups_by_cov(
            adata,
            groupby=CONDITION_NAME,
            covariate=CELL_TYPE,
            control_group=f"{CONTROL_LABEL}_1",
            n_genes=len(adata.var),
            key_added="rank_genes_groups_cov_all",
        )
    return adata


def get_dropout_non_zero_genes(adata: sc.AnnData) -> sc.AnnData:
    """
    Get dropout and non-zero genes

    Adapted from GEARS: https://github.com/snap-stanford/GEARS
    Original implementation in gears/data_utils.py

    Args:
        adata: AnnData object

    Returns:
        AnnData: Updated AnnData object with dropout and non-zero genes
    """
    # calculate mean expression for each condition
    unique_conditions = adata.obs.condition.unique()
    conditions2index = {}
    for i in unique_conditions:
        conditions2index[i] = np.where(adata.obs.condition == i)[0]

    condition2mean_expression = {}
    for i, j in conditions2index.items():
        condition2mean_expression[i] = np.mean(adata.X[j], axis=0)
    pert_list = np.array(list(condition2mean_expression.keys()))
    mean_expression = np.array(list(condition2mean_expression.values())).reshape(
        len(adata.obs.condition.unique()), adata.X.toarray().shape[1]
    )
    ctrl = mean_expression[np.where(pert_list == CONTROL_LABEL)[0]]

    # in silico modeling and upperbounding
    pert2pert_full_id = dict(adata.obs[[CONDITION, CONDITION_NAME]].values)
    pert_full_id2pert = dict(adata.obs[[CONDITION_NAME, CONDITION]].values)

    gene_id2idx = dict(zip(adata.var.index.values, range(len(adata.var))))
    gene_idx2id = dict(zip(range(len(adata.var)), adata.var.index.values))

    non_zeros_gene_idx = {}
    top_non_dropout_de_20 = {}
    top_non_zero_de_20 = {}
    non_dropout_gene_idx = {}

    for pert in tqdm(adata.uns["rank_genes_groups_cov_all"].keys()):
        p = pert_full_id2pert[pert]
        X = np.mean(adata[adata.obs.condition == p].X, axis=0)

        non_zero = np.where(np.array(X)[0] != 0)[0]
        zero = np.where(np.array(X)[0] == 0)[0]
        true_zeros = np.intersect1d(zero, np.where(np.array(ctrl)[0] == 0)[0])
        non_dropouts = np.concatenate((non_zero, true_zeros))

        top = adata.uns["rank_genes_groups_cov_all"][pert]
        gene_idx_top = [gene_id2idx[i] for i in top]

        non_dropout_20 = [i for i in gene_idx_top if i in non_dropouts][:20]
        non_dropout_20_gene_id = [gene_idx2id[i] for i in non_dropout_20]

        non_zero_20 = [i for i in gene_idx_top if i in non_zero][:20]
        non_zero_20_gene_id = [gene_idx2id[i] for i in non_zero_20]

        non_zeros_gene_idx[pert] = np.sort(non_zero)
        non_dropout_gene_idx[pert] = np.sort(non_dropouts)
        top_non_dropout_de_20[pert] = np.array(non_dropout_20_gene_id)
        top_non_zero_de_20[pert] = np.array(non_zero_20_gene_id)

    non_zero = np.where(np.array(X)[0] != 0)[0]
    zero = np.where(np.array(X)[0] == 0)[0]
    true_zeros = np.intersect1d(zero, np.where(np.array(ctrl)[0] == 0)[0])
    non_dropouts = np.concatenate((non_zero, true_zeros))

    adata.uns["top_non_dropout_de_20"] = top_non_dropout_de_20
    adata.uns["non_dropout_gene_idx"] = non_dropout_gene_idx
    adata.uns["non_zeros_gene_idx"] = non_zeros_gene_idx
    adata.uns["top_non_zero_de_20"] = top_non_zero_de_20

    return adata


# Name scanpy's DE reference group goes by in a temporary obs column. Datasets
# label their controls in their own way, so the group is built from the control
# column rather than requiring every dataset to be renamed to match.
DE_CONTROL_GROUP = "non-targeting"
DE_GROUP_COL = "_de_group"


def de_group_column(adata, pert_col: str) -> pd.Series:
    """Grouping for ``rank_genes_groups``: perturbation labels, controls merged.

    scanpy needs its ``reference`` to be one named group, which is the only
    reason controls need a shared name at all. Building it here keeps the
    dataset's own labels intact.
    """
    is_control = control_mask(adata)
    if not is_control.any():
        raise ValueError(
            f"No control cells to run DE against: {IS_CONTROL!r} is False everywhere."
        )
    groups = adata.obs[pert_col].astype(str).where(~is_control, DE_CONTROL_GROUP)
    if groups[~is_control].eq(DE_CONTROL_GROUP).any():
        raise ValueError(
            f"Non-control cells are labelled {DE_CONTROL_GROUP!r} in {pert_col!r}; "
            f"{IS_CONTROL} and {pert_col} disagree about which cells are controls."
        )
    return groups.astype("category")


def control_mask(adata) -> pd.Series:
    """Boolean mask of the control cells, from whichever column is present.

    ``is_control`` is the input contract, but ``_standardize_obs_format``
    consumes it and leaves ``control`` (0/1) in its place, so code that runs
    either side of standardization has to accept both. The perturbation column
    is deliberately not consulted: datasets label controls in their own way
    ("non-targeting", "control", "NTC", "DMSO", ...).
    """
    if IS_CONTROL in adata.obs.columns:
        return adata.obs[IS_CONTROL].astype(bool)
    if CONTROL in adata.obs.columns:
        return adata.obs[CONTROL].astype(int).astype(bool)
    raise KeyError(
        f"No control column: expected {IS_CONTROL!r} or {CONTROL!r} in obs, "
        f"got {list(adata.obs.columns)}."
    )


def filter_cells_by_pert_effect(
    adata: sc.AnnData, k: int = 10, direction: str = "down"
) -> Tuple[List[int], sc.AnnData]:
    """
    Drop "escaper" cells whose perturbation did not move its target gene.

    For ``direction="down"`` (knockdown) a perturbed cell is kept when its target
    gene expression is at or below the k-th percentile of control cells; for
    ``direction="up"`` (overexpression) when it is at or above the (100-k)-th
    percentile. Controls and perturbations whose target gene is not measured are
    kept unchanged.

    Args:
        adata: AnnData object
        k: Percentile threshold
        direction: "down" (knockdown) or "up" (overexpression)

    Returns:
        Tuple: per-perturbation counts of dropped cells, and the filtered AnnData
    """
    if direction not in ("down", "up"):
        raise ValueError(f"direction must be 'down' or 'up', got {direction!r}")
    perc_underk = []
    subset_idxs = []
    is_control = control_mask(adata)
    ctrl_adata = adata[is_control.values]
    # Datasets name their controls in their own way, so read the control labels
    # off the source-of-truth column rather than assuming one.
    control_labels = set(adata.obs.loc[is_control.values, GENE_NAME].astype(str))

    gene_names = adata.obs[GENE_NAME].unique()
    measured = set(adata.var.gene_name.values)
    # A label may name several targets ("A+B", the GEARS combination convention),
    # so resolve each target separately instead of looking the whole label up.
    gene_locs = {
        g: np.where(adata.var.gene_name == g)[0][0]
        for g in {t for name in gene_names for t in split_pert_targets(name)}
        if g in measured
    }
    ctrl_expr = ctrl_adata.X.toarray()
    thresh = np.percentile(ctrl_expr, k if direction == "down" else 100 - k, axis=0)

    logger.info("filtering cells by pert effect")
    for g in tqdm(gene_names):
        subset = adata[adata.obs[GENE_NAME] == g]

        if str(g) in control_labels:
            subset_idxs.append(subset.obs.index.values)
            continue

        targets = [t for t in split_pert_targets(g) if t in gene_locs]
        if targets:
            # A cell is kept only when every measured target of its perturbation
            # moved; for a single target this is the original behaviour.
            moved = np.ones(subset.n_obs, dtype=bool)
            for target in targets:
                gene_loc = gene_locs[target]
                subset_expr = subset.X[:, gene_loc].toarray().flatten()
                moved &= (
                    subset_expr <= thresh[gene_loc]
                    if direction == "down"
                    else subset_expr >= thresh[gene_loc]
                )
            perc_underk.append(np.sum(~moved))
            if len(targets) > 1:
                logger.info(
                    f"{g}: dropped {np.sum(~moved)} of {subset.n_obs} cells "
                    f"({len(targets)} targets must all respond)"
                )
            subset_idxs.append(subset.obs.index[moved].values)

        else:
            subset_idxs.append(subset.obs.index.values)

    subset_idxs = [item for sublist in subset_idxs for item in sublist]
    filtered_adata = adata[subset_idxs, :]

    return perc_underk, filtered_adata


def _load_adata(file_path: Path, debug: bool, pert_name: str) -> sc.AnnData:
    """
    Load AnnData object from file

    Args:
        file_path: path to the file
        debug: debug flag
    """
    if debug:
        adata = sc.read_h5ad(file_path, backed="r")
        most_common = set(adata.obs[pert_name].value_counts().index[:15])
        subset = adata.obs[pert_name].isin(most_common)
        adata = adata[subset, :].to_memory()
    else:
        adata = sc.read_h5ad(file_path)
        if GENE_NAME in adata.var.columns:
            adata.var = adata.var[[GENE_NAME]]
            adata.var_names = list(adata.var[GENE_NAME])
        else:
            # fall back to var_names when `GENE_NAME` is missing from `adata.var`
            adata.var[GENE_NAME] = list(adata.var_names)

        adata.var_names_make_unique()

    # Note that `CELL_TYPE` defaults to `cell_line`, which we might be imprecise
    # Here, we use `cell_type` in case the default is not present
    if "cell_type" in adata.obs.columns and CELL_TYPE not in adata.obs.columns:
        adata.obs[CELL_TYPE] = adata.obs["cell_type"]
    return adata


def _filter_adata_by_cells(
    adata: sc.AnnData, min_cells: int, pert_name: str
) -> sc.AnnData:
    """
    Filter AnnData object by minimum number of cells

    Args:
        adata: AnnData object
        min_cells: minimum number of cells
    """
    valid_perturbations = (
        (adata.obs[pert_name].value_counts() >= min_cells)
        .loc[lambda x: x]
        .index.tolist()
    )

    return adata[adata.obs[pert_name].isin(valid_perturbations)].copy()


def normalize_and_log_transform(
    adata: sc.AnnData, target_sum: Optional[int] = None
) -> sc.AnnData:
    """
    Normalize and log transform AnnData object

    Args:
        adata: AnnData object
    """
    if target_sum is not None:
        sc.pp.normalize_total(adata, target_sum=target_sum)
    else:
        sc.pp.normalize_total(adata)
    sc.pp.log1p(adata)
    return adata


def _filter_adata_by_perturbations(
    adata: sc.AnnData, valid_perturbations: List[str], pert_name: str
) -> sc.AnnData:
    """
    Filter AnnData object by valid perturbations

    Args:
        adata: AnnData object
        valid_perturbations: list of valid perturbations
    """
    adata = adata[
        (adata.obs[pert_name].isin(valid_perturbations)) | (adata.obs[IS_CONTROL])
    ].copy()

    return adata


def _ensure_required_columns(adata: sc.AnnData, pert_name: str) -> sc.AnnData:
    """
    Ensure the input AnnData object has the required columns

    Args:
        adata: AnnData object
    """
    required_columns = [pert_name, IS_CONTROL, BATCH_RAW, CELL_TYPE]

    for col in required_columns:
        if col not in adata.obs.columns:
            raise ValueError(f"Required column '{col}' is missing from adata.obs")


def _standardize_obs_format(
    adata: sc.AnnData, handler: PerturbationHandler
) -> sc.AnnData:
    """
    Standardize the AnnData obs object to what our model uses.
    Requires the original obs to have the following columns (check their actual columns in constants.py):
    - GENE_NAME
    - IS_CONTROL
    - BATCH_RAW
    - CELL_LINE
    Args:
        adata: AnnData object
        handler: PerturbationHandler instance for type-specific logic
    """
    pert_name = handler.pert_column_name

    _ensure_required_columns(adata, pert_name)

    adata.obs[CONDITION] = adata.obs[pert_name].astype(str)

    # Put each condition in canonical form one label at a time: a single target
    # becomes "GENE+ctrl", a combination stays "A+B" (sorted). Deciding this per
    # row is what lets a dataset mix singles and combinations: a blanket "+ctrl"
    # over all of them would turn "A+B" into "A+B+ctrl", and its dose into
    # "1+1+1" instead of "1+1".
    adata.obs.loc[~adata.obs[IS_CONTROL], CONDITION] = (
        adata.obs.loc[~adata.obs[IS_CONTROL], pert_name]
        .astype(str)
        .map(canonicalize_condition)
    )

    adata.obs.loc[adata.obs[IS_CONTROL], CONDITION] = CONTROL_LABEL
    adata.obs[CONDITION] = adata.obs[CONDITION].astype("category")
    adata.obs[CONTROL] = adata.obs[IS_CONTROL].astype(int).astype("category")
    adata.obs[BATCH] = adata.obs[BATCH_RAW].astype("category")
    adata.obs[CELL_TYPE] = adata.obs[CELL_TYPE]

    adata.var = adata.var[[GENE_NAME]]
    adata.var_names = list(adata.var[GENE_NAME])
    adata.var_names_make_unique()

    # Process dose info using handler (no if/else!)
    adata = handler.process_dose_info(adata)

    # Create condition name
    adata.obs[CONDITION_NAME] = adata.obs.apply(
        lambda x: "_".join([x[CELL_TYPE], x[CONDITION], x[DOSE]]), axis=1
    )

    # @TODO gene name is technically not needed
    adata.obs = adata.obs[
        [CONDITION, DOSE, CONTROL, BATCH, CELL_TYPE, CONDITION_NAME, pert_name]
    ]

    adata.obs = adata.obs.astype("category")
    adata.obs_names_make_unique()

    adata.X = sparse.csr_matrix(adata.X)

    return adata


def _rank_genes_groups_by_cov(
    adata: sc.AnnData,
    groupby: str,
    control_group: str,
    covariate: str,
    n_genes: int = 50,
    rankby_abs: bool = True,
    key_added: str = "rank_genes_groups_cov",
    return_dict: bool = False,
) -> Union[Dict, None]:
    """
    Rank genes groups by covariate

    Adapted from GEARS: https://github.com/snap-stanford/GEARS
    Original implementation in gears/data_utils.py

    Args:
        adata: AnnData object
        groupby: groupby column
        control_group: control group
        covariate: covariate column
        n_genes: number of genes
        rankby_abs: rank by absolute value
        key_added: key added
        return_dict: return dictionary
    """
    gene_dict = {}
    cov_categories = adata.obs[covariate].unique()
    for cov_cat in cov_categories:
        # name of the control group in the groupby obs column
        control_group_cov = "_".join([cov_cat, control_group])

        # subset adata to cells belonging to a covariate category
        adata_cov = adata[adata.obs[covariate] == cov_cat]

        min_samples = 2
        valid_groups = (
            adata_cov.obs[groupby].value_counts()[lambda x: x >= min_samples].index
        )
        adata_cov = adata_cov[adata_cov.obs[groupby].isin(valid_groups)]

        # compute DEGs
        sc.tl.rank_genes_groups(
            adata_cov,
            groupby=groupby,
            reference=control_group_cov,
            rankby_abs=rankby_abs,
            n_genes=n_genes,
            use_raw=False,
        )

        # add entries to dictionary of gene sets
        de_genes = pd.DataFrame(adata_cov.uns["rank_genes_groups"]["names"])
        for group in de_genes:
            gene_dict[group] = de_genes[group].tolist()

    adata.uns[key_added] = gene_dict

    if return_dict:
        return gene_dict
    return None
