"""
Data loading and preprocessing for genetic perturbation datasets.

- **Explicit inputs**: the caller passes full h5ad paths plus the train/test
  cell-line labels; no dataset registry or per-dataset metadata tables.
- **Files and cell lines are decoupled**: each cell's cell line is read from
  ``obs['cell_line']``. A file may contain several cell lines, and a cell line
  may span files. Preprocessing (cell filtering + DE) runs **per cell line**
  because the control reference is within-cell-line.
- **Uniform recipe**: perturbations are kept by differential expression
  (scanpy ``rank_genes_groups`` vs the controls), then by whether their target
  genes actually moved in the expected direction (``pert_effect_filter``).
- **Genetic perturbations**: keyed by ``gene_name``; ``is_control`` marks the
  controls, whatever ``gene_name`` calls them.

Required input ``obs`` columns (else a clear error is raised): ``cell_line`` (or
``cell_type``), ``gene_name``, ``is_control`` (bool), ``batch_num``. ``gene_name``
in ``var`` or usable ``var_names``.
"""

from typing import Dict, List, Optional, Tuple

import pandas as pd
import scanpy as sc
import numpy as np
from loguru import logger

from gspp.constants import GENE_NAME, CELL_TYPE, IS_CONTROL
from gspp.data.pert_handler import GeneticPertHandler
from gspp.data.pert_labels import split_pert_targets
from gspp.data.validation.validators import (
    validate_onboarding_data,
    validate_preprocessed_data,
)
from gspp.data.data_utils import (
    _filter_adata_by_cells,
    normalize_and_log_transform,
    _filter_adata_by_perturbations,
    _standardize_obs_format,
    control_mask,
    canonicalize_pert_label,
    looks_like_a_control_name,
    de_group_column,
    DE_CONTROL_GROUP,
    DE_GROUP_COL,
)

CONTROL_PERT = DE_CONTROL_GROUP

# pert_effect_filter value -> required sign of the target's relative change.
# None means "do not filter"; the effect statistics are still reported.
PERT_EFFECT_FILTERS = {"knockdown": -1, "overexpression": +1, None: 0}

#: Default minimum relative change a target must show, e.g. 0.30 = 30%.
MIN_PERT_EFFECT = 0.30

#: Warn when the filter removes more than this share of perturbations or cells.
PERT_EFFECT_WARN_FRACTION = 0.20


def normalize_pert_effect_filter(pert_effect_filter: Optional[str]) -> Optional[str]:
    """Validate ``pert_effect_filter``; maps "none"/"null"/"" (e.g. from the CLI) to None."""
    if isinstance(pert_effect_filter, str) and pert_effect_filter.lower() in (
        "none",
        "null",
        "",
    ):
        pert_effect_filter = None
    if pert_effect_filter not in PERT_EFFECT_FILTERS:
        raise ValueError(
            "pert_effect_filter must be one of "
            f"{list(PERT_EFFECT_FILTERS)}, got {pert_effect_filter!r}"
        )
    return pert_effect_filter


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

    # A perturbed cell carrying a control name contradicts is_control.
    # Canonicalization would quietly turn such a label into an empty string, so
    # stop here instead -- including for names that parse to a target but still
    # mean "control" ("DMSO", "vehicle", ...).
    perturbed = labels[~is_control]
    contradictory = sorted(
        set(
            perturbed[
                (canonical[~is_control] == "")
                | perturbed.map(looks_like_a_control_name)
            ]
        )
    )
    if contradictory:
        raise ValueError(
            f"Cells marked not-control carry the control labels {contradictory} in "
            f"{GENE_NAME!r}; {IS_CONTROL} and {GENE_NAME} disagree about which "
            "cells are controls."
        )

    # The mirror case: a control cell carrying a perturbation's label. Nothing
    # downstream would complain -- those cells would simply be averaged into
    # that perturbation, pulling its mean towards the control mean and hiding
    # a real effect -- so catch it here, before any count, DE or effect test.
    # Compared in canonical form on BOTH sides, so the answer does not depend
    # on which spelling each side happens to use: control "B+A" against
    # perturbed "A+B", or control "BRCA1+ctrl" against perturbed "BRCA1", are
    # the same collision as the literal one. The control labels are canonical
    # here only for the comparison; what is stored stays as the dataset wrote
    # it. A properly named control ("ctrl", "non-targeting") canonicalizes to
    # the empty string, which no perturbed label can be -- the check above has
    # already rejected those.
    control_canonical = labels[is_control].map(canonicalize_pert_label)
    shared = sorted(set(control_canonical) & set(canonical[~is_control]))
    if shared:
        raise ValueError(
            f"The labels {shared} in {GENE_NAME!r} are carried by both control "
            f"and perturbed cells, so {IS_CONTROL} and {GENE_NAME} disagree "
            "about which cells are controls. Give the control cells a label of "
            'their own ("ctrl", "non-targeting", "DMSO", ...).'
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
        sc.tl.rank_genes_groups(adata, groupby=DE_GROUP_COL, reference=DE_CONTROL_GROUP)
        de = adata.uns["rank_genes_groups"]
        counts = {
            g: int(np.sum(de["pvals_adj"][g] < 0.05)) for g in de["names"].dtype.names
        }
    finally:
        del adata.obs[DE_GROUP_COL]
        adata.uns.pop("rank_genes_groups", None)
    return [
        g
        for g, c in counts.items()
        if c >= min_de_genes and g not in (CONTROL_PERT, "")
    ]


def target_effect_table(adata: sc.AnnData, pert_col: str = GENE_NAME) -> pd.DataFrame:
    """Per evaluable perturbation, how far each measured target moved vs the controls.

    One row per (perturbation, target), with
    ``rel_change = (perturbed_mean - control_mean) / control_mean``.
    """
    is_control = control_mask(adata).values
    labels = np.asarray(adata.obs[pert_col]).astype(str)
    measured = {
        str(g): i for i, g in enumerate(np.asarray(adata.var[GENE_NAME]).astype(str))
    }
    # Work on the expression scale: a 30% change in a log mean is nearer a 75%
    # change in expression. uns["log1p"] is scanpy's marker that log1p ran.
    log_scale = "log1p" in adata.uns

    def column(mask_or_rows, j):
        col = adata.X[mask_or_rows, j]
        values = (
            np.asarray(col.todense()).ravel()
            if hasattr(col, "todense")
            else np.asarray(col).ravel()
        )
        return np.expm1(values) if log_scale else values

    rows = []
    # Only perturbed cells: is_control decides, not the label. A dataset whose
    # controls carry a perturbation's label would otherwise dilute that
    # perturbation's mean towards the control mean and hide a real effect.
    for label in pd.unique(labels[~is_control]):
        # An unmeasured target has no defined change, so it is left out here and
        # filter_perturbations_by_effect keeps perturbations it cannot judge.
        targets = [t for t in split_pert_targets(label) if t in measured]
        if not targets:
            continue
        sel = (labels == label) & ~is_control
        for target in targets:
            j = measured[target]
            ctrl_mean = float(column(is_control, j).mean())
            if ctrl_mean == 0:
                continue  # relative change undefined
            pert_mean = float(column(sel, j).mean())
            rows.append(
                dict(
                    perturbation=label,
                    target=target,
                    n_cells=int(sel.sum()),
                    control_mean=ctrl_mean,
                    perturbed_mean=pert_mean,
                    rel_change=(pert_mean - ctrl_mean) / ctrl_mean,
                )
            )
    return pd.DataFrame(
        rows,
        columns=[
            "perturbation",
            "target",
            "n_cells",
            "control_mean",
            "perturbed_mean",
            "rel_change",
        ],
    )


def filter_perturbations_by_effect(
    adata: sc.AnnData,
    pert_effect_filter: Optional[str],
    min_effect: float = MIN_PERT_EFFECT,
    pert_col: str = GENE_NAME,
) -> Tuple[sc.AnnData, pd.DataFrame]:
    """Keep perturbations whose targets moved ``min_effect`` the expected way.

    Every evaluable target must clear the bar, so a combination is kept only if
    both of its genes responded. ``pert_effect_filter=None`` filters nothing but
    still reports the statistics.

    Returns the (possibly filtered) AnnData and the per-target effect table.
    """
    sign = PERT_EFFECT_FILTERS[normalize_pert_effect_filter(pert_effect_filter)]
    # A negative or NaN bar silently reverses or empties the selection: with
    # min_effect=-0.3, "knockdown" would accept a target that rose by 20%.
    # Values above 1 are fine -- a 400% rise is a reasonable CRISPRa bar.
    if not np.isfinite(min_effect) or min_effect < 0:
        raise ValueError(
            f"min_pert_effect must be a finite, non-negative relative change, "
            f"got {min_effect!r}"
        )
    effects = target_effect_table(adata, pert_col)

    label = pert_effect_filter or "off"
    if effects.empty:
        logger.info(
            f"perturbation-effect filter ({label}): no target gene is measured, "
            "nothing to evaluate"
        )
        return adata, effects

    median = float(effects.rel_change.median())
    logger.info(
        f"perturbation-effect filter ({label}, "
        f"minimum {min_effect:.0%} change): "
        f"{effects.perturbation.nunique()} perturbations evaluable, "
        f"median target change {median:+.0%}"
    )

    if sign != 0 and np.sign(median) != sign:
        logger.warning(
            f"pert_effect_filter is {pert_effect_filter!r}, which expects targets to "
            f"move {'down' if sign < 0 else 'up'}, but the median target moves "
            f"{median:+.0%}. If this screen is the other modality (CRISPRa activates, "
            "CRISPRi/Cas9 reduce), this setting discards the cells that responded."
        )

    if sign == 0:
        return adata, effects

    # On the mean, not per cell: with single-cell dropout one cell's count says
    # little about that cell, while the mean over a perturbation's cells is a
    # stable estimate of whether the guide worked.
    responded = (
        effects.rel_change <= -min_effect
        if sign < 0
        else effects.rel_change >= min_effect
    )
    kept = set(
        effects.loc[
            responded.groupby(effects.perturbation).transform("all"), "perturbation"
        ]
    )
    evaluable = set(effects.perturbation)
    all_labels = set(np.asarray(adata.obs[pert_col]).astype(str))
    keep_labels = kept | (all_labels - evaluable)  # unjudgeable perturbations stay

    n_before, cells_before = len(evaluable), adata.n_obs
    adata = _filter_adata_by_perturbations(adata, sorted(keep_labels), pert_col)
    dropped_perts = n_before - len(kept)
    dropped_cells = cells_before - adata.n_obs
    pert_frac = dropped_perts / n_before if n_before else 0.0
    cell_frac = dropped_cells / cells_before if cells_before else 0.0

    message = (
        f"perturbation-effect filter ({label}): dropped {dropped_perts} of "
        f"{n_before} evaluable perturbations ({pert_frac:.1%}) and "
        f"{dropped_cells} of {cells_before} cells ({cell_frac:.1%})"
    )
    if max(pert_frac, cell_frac) > PERT_EFFECT_WARN_FRACTION:
        logger.warning(
            message + f" -- over {PERT_EFFECT_WARN_FRACTION:.0%}. Check that "
            f"pert_effect_filter={pert_effect_filter!r} matches this screen's "
            "modality and that min_pert_effect is right for it."
        )
    else:
        logger.info(message)
    return adata, effects


def preprocess_genetic(
    adata: sc.AnnData,
    *,
    min_cells: int = 25,
    min_de_genes: int = 50,
    target_sum: int = 4000,
    pert_effect_filter: Optional[str] = None,
    min_pert_effect: float = MIN_PERT_EFFECT,
    use_validation: bool = True,
) -> sc.AnnData:
    """Uniform recipe for the cells of a single cell line.

    Steps: drop perts with < min_cells cells -> normalize_total + log1p -> keep
    perts with >= min_de_genes DEGs (scanpy) -> drop perts whose targets did not
    move per ``pert_effect_filter`` -> standardize obs schema. ``cell_line`` is
    read from obs and preserved.

    Args:
        pert_effect_filter: "knockdown" keeps perturbations whose target genes
            fell by at least ``min_pert_effect``; "overexpression" keeps those
            that rose by at least as much; None (the default) filters nothing
            but still reports how far the targets moved, which is how you find
            out which setting this dataset needs.
        min_pert_effect: minimum relative change, e.g. 0.30 for 30%.
        use_validation: check obs against the onboarding schema on the way in
            and the preprocessed schema on the way out. Warnings only -- these
            describe the contract rather than enforce it; the errors that must
            stop a run are raised by the steps themselves.
    """
    if use_validation:
        validate_onboarding_data(adata)
    adata = _canonicalize_pert_labels(adata)
    adata = _filter_adata_by_cells(adata, min_cells, GENE_NAME)
    adata = normalize_and_log_transform(adata, target_sum)
    valid = valid_perturbations_by_de(adata, min_de_genes)
    adata = _filter_adata_by_perturbations(adata, valid, GENE_NAME)
    adata, _ = filter_perturbations_by_effect(
        adata, pert_effect_filter, min_pert_effect
    )
    adata = _standardize_obs_format(adata, GeneticPertHandler())
    if use_validation:
        validate_preprocessed_data(adata)
    return adata


def read_generic_datasets(
    data_paths: List[str],
    cell_types: List[str],
    *,
    min_cells: int = 25,
    min_de_genes: int = 50,
    target_sum: int = 4000,
    pert_effect_filter: Optional[str] = None,
    min_pert_effect: float = MIN_PERT_EFFECT,
    use_validation: bool = True,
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
        adata_ct = (
            subs[0] if len(subs) == 1 else sc.concat(subs, join="inner", merge="unique")
        )
        processed[ct] = preprocess_genetic(
            adata_ct,
            min_cells=min_cells,
            min_de_genes=min_de_genes,
            target_sum=target_sum,
            pert_effect_filter=pert_effect_filter,
            min_pert_effect=min_pert_effect,
            use_validation=use_validation,
        )
    return processed
