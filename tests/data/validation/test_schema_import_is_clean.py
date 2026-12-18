"""Validating an observation must not reconfigure the caller's logging.

``gspp.data.data_utils`` calls ``logger.remove()`` and adds its own stdout sink
at import. A schema validator that reaches into it would drop whatever sinks the
application had configured -- a file, telemetry -- as a side effect of checking
one row. The label helpers the schemas need therefore live in
``gspp.data.pert_labels``, which imports nothing that configures logging.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

from gspp.data.validation.schemas import (
    GeneticOnboardingObsSchema,
    GeneticPreprocessedObsSchema,
)


def test_schemas_do_not_pull_in_data_utils():
    """In a fresh interpreter, importing the schemas must not import data_utils."""
    code = (
        "import sys; import gspp.data.validation.schemas as s; "
        "print('data_utils' if 'gspp.data.data_utils' in sys.modules else 'clean')"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "clean", out.stdout


def test_validating_keeps_the_callers_sinks():
    """A caller's loguru configuration survives validation of a row."""
    from loguru import logger

    seen = []
    logger.remove()
    sink_id = logger.add(seen.append, level="DEBUG")
    try:
        GeneticOnboardingObsSchema(
            gene_name="BRCA1", is_control=False, cell_line="K562", batch_num="1"
        )
        logger.info("still here")
    finally:
        logger.remove(sink_id)

    assert any("still here" in str(m) for m in seen), seen


def _preprocessed(condition: str, is_control: bool = False):
    return {
        "gene_name": "non-targeting" if is_control else condition.split("+")[0],
        "is_control": is_control,
        "cell_line": "K562",
        "batch_num": "1",
        "condition": condition,
        "dose": "1+1",
        "control": 1 if is_control else 0,
        "batch": "batch_1",
        "condition_name": f"K562_{condition}_1+1",
    }


@pytest.mark.parametrize("condition", ["BRCA1+ctrl", "A+B", "MAPK1+DUSP9"])
def test_preprocessed_accepts_singles_and_combinations(condition):
    """A combination names its targets and carries no '+ctrl'."""
    assert GeneticPreprocessedObsSchema(**_preprocessed(condition)).condition == condition


@pytest.mark.parametrize("condition", ["BRCA1", "ctrl"])
def test_preprocessed_rejects_bad_non_control_conditions(condition):
    with pytest.raises(Exception):
        GeneticPreprocessedObsSchema(**_preprocessed(condition))
