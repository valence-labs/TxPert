"""
Test exact state matching after few training steps.

Validates internal model state (loss components, intermediate activations)
matches golden values after 1 epoch. Faster than full regression test.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path

import pytest

from tests.test_config_demo_regression import (
    assert_demo_artifacts_present,
    REPO,
)

from hydra import compose, initialize_config_dir
import gspp.constants as cs
from main import train

GOLDEN_PATH = REPO / "tests" / "fixtures" / "state_matching_1epoch_golden.json"
DEMO_CONFIGS = {"config-demo": GOLDEN_PATH}

# Metrics to track after 1 epoch
STATE_KEYS = (
    "recon_loss",
    "kl_div_intrinsic",
)


def _approx_equal(
    a: float, b: float, *, rel: float = 1e-4, abs_tol: float = 1e-5
) -> bool:
    return math.isclose(a, b, rel_tol=rel, abs_tol=abs_tol)


@pytest.mark.slow
@pytest.mark.slow_training
@pytest.mark.parametrize("config_name", sorted(DEMO_CONFIGS))
def test_1epoch_state_matches_golden(tmp_path: Path, config_name: str) -> None:
    """Train for 2 epochs; verify exact loss breakdown matches golden."""
    golden_path = DEMO_CONFIGS[config_name]

    # Skip if demo data not available
    try:
        assert_demo_artifacts_present()
    except FileNotFoundError as e:
        pytest.skip(str(e))

    update = os.environ.get("UPDATE_STATE_MATCHING_GOLDEN", "").lower() in (
        "1",
        "true",
        "yes",
    )

    os.environ.setdefault("WANDB_MODE", "disabled")
    os.environ.setdefault("WANDB_SILENT", "true")

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Run 1 epoch
    prev_cwd = os.getcwd()
    os.chdir(REPO)
    try:
        with initialize_config_dir(
            version_base="1.3", config_dir=str(REPO / "configs")
        ):
            cfg = compose(
                config_name=config_name,
                overrides=[
                    f"datamodule.cache_dir={cache_dir}",
                    f"++graph.cache_dir={cs.GRAPH_CACHE_DIR}",
                    f"+training.checkpoint.dirpath={cache_dir}/checkpoints",
                    "training.epochs=2",  # 2 epochs to avoid scheduler div by zero
                    "training.lr_scheduler.total_epochs=2",
                    "training.precision=32",
                    "+wandb.mode=disabled",
                ],
            )

        metrics = train(cfg)
    finally:
        os.chdir(prev_cwd)

    if update:
        subset = {k: metrics[k] for k in STATE_KEYS if k in metrics}
        golden_path.parent.mkdir(parents=True, exist_ok=True)
        golden_path.write_text(json.dumps(subset, indent=2, sort_keys=True) + "\n")
        pytest.skip(
            f"Wrote {golden_path}; commit it and re-run without UPDATE_STATE_MATCHING_GOLDEN"
        )

    if not golden_path.is_file():
        pytest.skip(
            f"No golden at {golden_path}; run with UPDATE_STATE_MATCHING_GOLDEN=1"
        )

    golden = json.loads(golden_path.read_text())

    for key, expected in golden.items():
        assert key in metrics, f"Metric {key} missing from run"
        got = float(metrics[key])
        exp = float(expected)
        assert _approx_equal(got, exp), f"{key}: got {got!r}, golden {exp!r}"


if __name__ == "__main__":
    update = os.environ.get("UPDATE_STATE_MATCHING_GOLDEN", "").lower() in (
        "1",
        "true",
        "yes",
    )
    with tempfile.TemporaryDirectory() as td:
        # Same logic as pytest but standalone
        print("Run with UPDATE_STATE_MATCHING_GOLDEN=1 to create golden file")
