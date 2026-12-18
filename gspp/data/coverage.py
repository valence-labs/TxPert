"""
Gene-symbol coverage check for the generic (release) path.

A perturbation only has a model representation if its gene symbol is a node in the
knowledge graph(s) the run uses. This checks how well the data's perturbation
symbols are represented in the configured graph gene universe, and fails/warns
transparently instead of silently producing isolated (unrepresented) nodes.
"""

import warnings
from typing import Iterable

from gspp.constants import CONTROL_LABEL


def check_pert_graph_coverage(
    pert_symbols: Iterable[str],
    graph_gene_set: Iterable[str],
    *,
    fail_below: float = 0.05,
    warn_below: float = 0.5,
) -> float:
    """Fraction of perturbation gene symbols present in the graph gene universe.

    Raises ValueError below ``fail_below`` (wrong symbols/organism/format), warns
    below ``warn_below`` (degraded coverage), else returns the fraction quietly.
    The control label is ignored.
    """
    perts = {str(p) for p in pert_symbols if str(p) != CONTROL_LABEL}
    if not perts:
        return 0.0

    graph_genes = {str(g) for g in graph_gene_set}
    matched = perts & graph_genes
    frac = len(matched) / len(perts)
    unmatched = sorted(perts - matched)[:10]
    summary = (
        f"{len(matched)}/{len(perts)} ({frac:.1%}) perturbation gene symbols are in "
        f"the configured graph gene universe; example unmatched: {unmatched}"
    )

    if frac < fail_below:
        raise ValueError(
            f"Data perturbations barely match the knowledge graph "
            f"({frac:.1%} < {fail_below:.0%}). Ensure gene_name values are HGNC "
            f"symbols compatible with the configured graph(s) (see onboarding docs). "
            f"{summary}"
        )
    if frac < warn_below:
        warnings.warn(f"Low graph coverage: {summary} — results will be degraded.")
    return frac
