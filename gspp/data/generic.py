"""
Data loading and preprocessing for genetic perturbation datasets.

- **Explicit inputs**: the caller passes full h5ad paths plus the train/test
  cell-line labels; no dataset registry or per-dataset metadata tables.
- **Files and cell lines are decoupled**: each cell's cell line is read from
  ``obs['cell_line']``. A file may contain several cell lines, and a cell line
  may span files. Preprocessing (cell filtering + DE) runs **per cell line**
  because the control reference is within-cell-line.
- **Uniform recipe**: perturbations are kept by differential expression
  (scanpy ``rank_genes_groups`` vs the controls), then cells whose target gene
  did not respond ("escapers") are dropped according to ``escaper_filter``.
- **Genetic perturbations**: keyed by ``gene_name``; ``is_control`` marks the
  controls, whatever ``gene_name`` calls them.

Required input ``obs`` columns (else a clear error is raised): ``cell_line`` (or
``cell_type``), ``gene_name``, ``is_control`` (bool), ``batch_num``. ``gene_name``
in ``var`` or usable ``var_names``.
"""
from typing import Dict, List, Optional

import scanpy as sc
import numpy as np

from gspp.constants import GENE_NAME, CELL_TYPE, IS_CONTROL
from gspp.data.pert_handler import GeneticPertHandler
from gspp.data.data_utils import (
    _filter_adata_by_cells,
    normalize_and_log_transform,
    _filter_adata_by_perturbations,
    _standardize_obs_format,
    filter_cells_by_pert_effect,
    canonicalize_pert_label,
    de_group_column,
    DE_CONTROL_GROUP,
    DE_GROUP_COL,
)

CONTROL_PERT = DE_CONTROL_GROUP

# escaper_filter value -> direction for filter_cells_by_pert_effect (None = off)
ESCAPER_FILTERS = {"knockdown": "down", "overexpression": "up", None: None}


def normalize_escaper_filter(escaper_filter: Optional[str]) -> Optional[str]:
    """Validate ``escaper_filter``; maps "none"/"null"/"" (e.g. from the CLI) to None."""
    if isinstance(escaper_filter, str) and escaper_filter.lower() in ("none", "null", ""):
        escaper_filter = None
    if escaper_filter not in ESCAPER_FILTERS:
        raise ValueError(
            f"escaper_filter must be one of {list(ESCAPER_FILTERS)}, got {escaper_filter!r}"
        )
    return escaper_filter


def _load_generic_adata(path) -> sc.AnnData:
    """Read an h5ad, canonicalize ``var`` to ``gene_name``, ensure ``cell_line``."""
    adata = sc.read_h5ad(path)

    if GENE_NAME not in adata.var.columns:
        adata.var[GENE_NAME] = list(adata.var_names)
    adata.var = adata.var[[GENE_NAME]]
    adata.var_names = list(adata.var[GENE_NAME])
    adata.var_names_make_unique()

    if CELL_TYPE not in adata.obs.columns:
        if "cell_type" in adata.obs.columns:
            adata.obs[CELL_TYPE] = adata.obs["cell_type"]
        else:
            raise ValueError(
                f"{path}: generic path requires obs['{CELL_TYPE}'] (or 'cell_type') "
                f"to assign cells to cell lines."
            )
    return adata


def _canonicalize_pert_labels(adata: sc.AnnData) -> sc.AnnData:
    """Put ``gene_name`` in canonical form for the perturbed cells.

    Target order carries no meaning, so "B+A" and "A+B" must be one group
    before cells are counted and DE is run -- otherwise one perturbation is
    split in two, and each half can fall below ``min_cells``. Control cells are
    left alone: ``is_control`` identifies them, and their label is their own.
    """
    is_control = adata.obs[IS_CONTROL].astype(bool)
    labels = adata.obs[GENE_NAME].astype(str)
    canonical = labels.copy()
    canonical[~is_control] = labels[~is_control].map(canonicalize_pert_label)

    # A perturbed cell whose label names no target is a control label on a cell
    # is_control says is not a control. Canonicalization would quietly turn it
    # into an empty label, so stop here instead.
    contradictory = sorted(set(labels[~is_control][canonical[~is_control] == ""]))
    if contradictory:
        raise ValueError(
            f"Cells marked not-control carry the control labels {contradictory} in "
            f"{GENE_NAME!r}; {IS_CONTROL} and {GENE_NAME} disagree about which "
            "cells are controls."
        )

    if canonical.equals(labels):
        return adata
    adata.obs[GENE_NAME] = canonical.astype("category")
    return adata


def valid_perturbations_by_de(
    adata: sc.AnnData, min_de_genes: int, pert_col: str = GENE_NAME
) -> List[str]:
    """Perturbations with >= ``min_de_genes`` DEGs vs the control cells.

    DE via scanpy ``rank_genes_groups`` (adjusted p < 0.05). scanpy needs the
    reference to be one named group, so the control cells are grouped under
    ``CONTROL_PERT`` in a temporary column; ``is_control`` decides which cells
    those are, whatever ``pert_col`` calls them.
    """
    adata.obs[DE_GROUP_COL] = de_group_column(adata, pert_col)
    try:
        sc.tl.rank_genes_groups(
            adata, groupby=DE_GROUP_COL, reference=DE_CONTROL_GROUP
        )
        de = adata.uns["rank_genes_groups"]
        counts = {
            g: int(np.sum(de["pvals_adj"][g] < 0.05)) for g in de["names"].dtype.names
        }
    finally:
        del adata.obs[DE_GROUP_COL]
        adata.uns.pop("rank_genes_groups", None)
    return [
        g for g, c in counts.items() if c >= min_de_genes and g not in (CONTROL_PERT, "")
    ]


def preprocess_genetic(
    adata: sc.AnnData,
    *,
    min_cells: int = 25,
    min_de_genes: int = 50,
    target_sum: int = 4000,
    escaper_filter: Optional[str] = "knockdown",
) -> sc.AnnData:
    """Uniform recipe for the cells of a single cell line.

    Steps: drop perts with < min_cells cells -> normalize_total + log1p -> keep
    perts with >= min_de_genes DEGs (scanpy) -> standardize obs schema -> drop
    escaper cells per ``escaper_filter``. ``cell_line`` is read from obs and
    preserved.

    Args:
        escaper_filter: "knockdown" drops perturbed cells whose target gene is
            above the 10th percentile of controls; "overexpression" drops those
            below the 90th percentile; None keeps all cells (e.g. CRISPR knockout,
            where target mRNA is not a reliable readout).
    """
    direction = ESCAPER_FILTERS[normalize_escaper_filter(escaper_filter)]
    adata = _canonicalize_pert_labels(adata)
    adata = _filter_adata_by_cells(adata, min_cells, GENE_NAME)
    adata = normalize_and_log_transform(adata, target_sum)
    valid = valid_perturbations_by_de(adata, min_de_genes)
    adata = _filter_adata_by_perturbations(adata, valid, GENE_NAME)
    adata = _standardize_obs_format(adata, GeneticPertHandler())
    if direction is not None:
        _, adata = filter_cells_by_pert_effect(adata, direction=direction)
    return adata


def read_generic_datasets(
    data_paths: List[str],
    cell_types: List[str],
    *,
    min_cells: int = 25,
    min_de_genes: int = 50,
    target_sum: int = 4000,
    escaper_filter: Optional[str] = "knockdown",
) -> Dict[str, sc.AnnData]:
    """Load explicit files and return {cell_type: preprocessed AnnData}.

    Cells are assigned to cell lines by ``obs['cell_line']``; a cell line's cells
    are gathered across all given files (intersect genes if it spans files) and
    preprocessed once. Only the requested ``cell_types`` are processed.
    """
    raws = [_load_generic_adata(p) for p in data_paths]

    processed: Dict[str, sc.AnnData] = {}
    for ct in cell_types:
        subs = [
            r[r.obs[CELL_TYPE].astype(str) == ct].copy()
            for r in raws
            if (r.obs[CELL_TYPE].astype(str) == ct).any()
        ]
        if not subs:
            raise ValueError(
                f"cell_type '{ct}' not found in obs['{CELL_TYPE}'] of any of: {list(data_paths)}"
            )
        adata_ct = subs[0] if len(subs) == 1 else sc.concat(subs, join="inner", merge="unique")
        processed[ct] = preprocess_genetic(
            adata_ct,
            min_cells=min_cells,
            min_de_genes=min_de_genes,
            target_sum=target_sum,
            escaper_filter=escaper_filter,
        )
    return processed
