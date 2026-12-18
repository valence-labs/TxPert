"""Perturbation label helpers, free of import-time side effects.

These are pure string functions, split out from ``data_utils`` so that code
which only needs to read a label -- the validation schemas, for one -- does not
have to import the data stack. ``data_utils`` configures loguru at import, so
importing it from inside a validator would drop whatever sinks the caller had
set up, just to check one row.

Conditions follow the GEARS convention: ``"GENE+ctrl"`` for a single
perturbation, ``"A+B"`` for a combination, ``"ctrl"`` for a control.
"""

from __future__ import annotations

from typing import List

from gspp.constants import CONTROL_LABEL

# Labels a dataset may use for its controls, in the perturbation column.
CONTROL_ALIASES = (CONTROL_LABEL, "non-targeting")


def split_pert_targets(label: str) -> List[str]:
    """The perturbation targets a condition or perturbation label names.

    Returns an empty list for a control label, so "names no target" is the test
    for whether a label is a control one.
    """
    label = str(label)
    if label in CONTROL_ALIASES:
        return []
    return [p for p in label.split("+") if p and p != CONTROL_LABEL]


def canonicalize_condition(label: str) -> str:
    """Canonical condition: ``"GENE+ctrl"``, ``"A+B"`` (sorted), or ``"ctrl"``."""
    targets = split_pert_targets(label)
    if not targets:
        return CONTROL_LABEL
    if len(targets) == 1:
        return f"{targets[0]}+{CONTROL_LABEL}"
    return "+".join(sorted(targets))


def canonicalize_pert_label(label: str) -> str:
    """Canonical grouping label for a perturbation: targets sorted, no suffix.

    ``"B+A"`` and ``"A+B"`` name one perturbation, as do ``"A"`` and
    ``"A+ctrl"``. Grouping has to see that before cells are counted or DE is
    run: otherwise one perturbation is split across two groups, and each half
    can fall under ``min_cells`` and be dropped although together they are well
    over it. Unlike :func:`canonicalize_condition` this adds no ``+ctrl``, so
    the label stays a gene symbol (or a ``+``-joined set of them).
    """
    return "+".join(sorted(split_pert_targets(label)))
