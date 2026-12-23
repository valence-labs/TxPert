"""Perturbation label helpers.

Pure string functions, kept apart from ``data_utils`` so that code which only
needs to read a label -- the validation schemas, for one -- does not have to
import the data stack to check a row.

Conditions follow the GEARS convention: ``"GENE+ctrl"`` for a single
perturbation, ``"A+B"`` for a combination, ``"ctrl"`` for a control.
"""

from __future__ import annotations

from typing import List

from gspp.constants import CONTROL_LABEL

# Labels a dataset may use for its controls, in the perturbation column. These
# are the ones canonicalization treats as naming no target.
CONTROL_ALIASES = (CONTROL_LABEL, "non-targeting")

# Names that conventionally mean "this cell is a control", used only to catch a
# cell that ``is_control`` says is perturbed while its label says otherwise.
# Deliberately wider than CONTROL_ALIASES and deliberately not used for parsing:
# a dataset is free to name a perturbation anything, and only the contradiction
# with ``is_control`` is an error.
CONTROL_NAME_HINTS = frozenset(
    {
        "ctrl",
        "control",
        "controls",
        "non-targeting",
        "nontargeting",
        "non_targeting",
        "ntc",
        "dmso",
        "vehicle",
        "untreated",
        "mock",
    }
)


def looks_like_a_control_name(label: str) -> bool:
    """Whether a perturbation label conventionally names a control.

    Case- and whitespace-insensitive. Used for the ``is_control`` contradiction
    check only; it never decides how a label is parsed.
    """
    return str(label).strip().lower() in CONTROL_NAME_HINTS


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
