"""
Test that training with same seed produces identical results.

Validates full reproducibility of the training pipeline including:
- Data preprocessing and splitting
- Model initialization
- Training loop (forward/backward passes)
- Metric computation

Uses config-demo.yaml which has training.fully_deterministic: true
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tests.test_config_demo_regression import (
    run_config_demo_regression,
    assert_demo_artifacts_present,
    GOLDEN_KEYS,
)


@pytest.mark.slow
@pytest.mark.slow_training
@pytest.mark.determinism
def test_determinism_exact_match(tmp_path: Path) -> None:
    """Run config-demo twice with same seed; verify identical metrics."""

    # Skip if demo data not available
    try:
        assert_demo_artifacts_present()
    except FileNotFoundError as e:
        pytest.skip(str(e))

    os.environ.setdefault("WANDB_MODE", "disabled")
    os.environ.setdefault("WANDB_SILENT", "true")

    # Run 1 - fresh cache
    cache1 = tmp_path / "cache1"
    cache1.mkdir(parents=True)
    metrics1 = run_config_demo_regression(
        cache1,
        update_golden=False,
        compare_to_golden=False,  # Don't compare, just collect
        check_artifacts=False,
    )

    # Run 2 - fresh cache (isolated to prevent cache contamination)
    cache2 = tmp_path / "cache2"
    cache2.mkdir(parents=True)
    metrics2 = run_config_demo_regression(
        cache2,
        update_golden=False,
        compare_to_golden=False,
        check_artifacts=False,
    )

    # Exact match required (config-demo has fully_deterministic: true)
    for key in GOLDEN_KEYS:
        val1 = metrics1.get(key)
        val2 = metrics2.get(key)

        assert val1 is not None, f"Metric {key} missing from run 1"
        assert val2 is not None, f"Metric {key} missing from run 2"
        assert val1 == val2, (
            f"{key}: run1={val1:.10f} != run2={val2:.10f}\n"
            f"Training is not deterministic despite fully_deterministic=True"
        )
