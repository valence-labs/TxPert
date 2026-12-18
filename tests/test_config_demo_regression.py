"""
Regression test: train with ``config-demo`` and compare Lightning ``callback_metrics`` scalars
to a committed golden JSON.

**Prerequisites** (otherwise the test is skipped):

- Demo h5ad under repo ``data/demo/source/`` (regenerate with ``scripts/make_demo_data.py``)
- The STRING graph under ``<graph.cache_dir>/graphs/string/`` (the same path as normal
  training; see ``docs/PATH_SETUP.md``)

**Pytest**::

    UPDATE_CONFIG_DEMO_GOLDEN=1 pytest tests/test_config_demo_regression.py -v --tb=short

**Without pytest** (from repo root)::

    python tests/test_config_demo_regression.py
    UPDATE_CONFIG_DEMO_GOLDEN=1 python tests/test_config_demo_regression.py

Then commit ``tests/fixtures/config_demo_regression_golden.json``.

The run forces fp32 + isolated cache dir for stable numbers across machines that share the golden.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import pytest

import gspp.constants as cs
from hydra import compose, initialize_config_dir

from main import train

REPO = Path(__file__).resolve().parents[1]
GOLDEN_PATH = REPO / "tests" / "fixtures" / "config_demo_regression_golden.json"
DEMO_CONFIGS = {"config-demo": GOLDEN_PATH}

# Metrics to store when updating golden (edit to match what you care about).
GOLDEN_KEYS = (
    "recon_loss",
    "kl_div_intrinsic",
    "val_pearson_delta",
    "test_pearson_delta",
)


def _approx_equal(
    a: float, b: float, *, rel: float = 1e-4, abs_tol: float = 1e-5
) -> bool:
    return math.isclose(a, b, rel_tol=rel, abs_tol=abs_tol)


def assert_demo_artifacts_present() -> None:
    """Fail if the demo inputs are missing.

    data/demo/source/*.h5ad are tracked in the repository, so absence is a
    real failure, not an environment the tests should skip. Callers used to
    catch FileNotFoundError here and skip, which silently removed five tests
    from the run.
    """
    paths = [
        REPO / "data" / "demo" / "source" / name
        for name in ("AAA.h5ad", "BBB.h5ad", "CCC.h5ad")
    ]
    missing = [str(p) for p in paths if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing tracked demo files: "
            + "; ".join(missing)
            + ". They ship with the repository; regenerate with "
            "`uv run python scripts/make_demo_data.py`."
        )


def run_config_demo_regression(
    cache_dir: Path | str,
    *,
    repo_root: Path | None = None,
    update_golden: bool = False,
    compare_to_golden: bool = True,
    check_artifacts: bool = True,
    config_name: str = "config-demo",
    golden_path: Path | None = None,
) -> dict[str, float]:
    """
    Run ``config-demo`` training (same overrides as the pytest test) and return Lightning metrics.

    Parameters
    ----------
    cache_dir
        Writable directory for processed cache (use a fresh temp dir for reproducibility).
    repo_root
        Repository root (default: parent of ``tests/``).
    update_golden
        If True, write ``tests/fixtures/config_demo_regression_golden.json`` from ``GOLDEN_KEYS``.
    compare_to_golden
        If True and ``update_golden`` is False, assert metrics match the golden file.
    check_artifacts
        If True, call ``assert_demo_artifacts_present()`` before training.

    Returns
    -------
    dict
        Scalar metrics from ``main.train()`` / ``trainer.callback_metrics``.
    """
    repo = Path(repo_root) if repo_root is not None else REPO
    golden_path = Path(golden_path) if golden_path is not None else GOLDEN_PATH
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    if check_artifacts:
        assert_demo_artifacts_present()

    prev_cwd = os.getcwd()
    os.chdir(repo)
    try:
        os.environ.setdefault("WANDB_MODE", "disabled")
        os.environ.setdefault("WANDB_SILENT", "true")

        with initialize_config_dir(
            version_base="1.3", config_dir=str(repo / "configs")
        ):
            cfg = compose(
                config_name=config_name,
                overrides=[
                    f"datamodule.cache_dir={cache_dir}",
                    f"++graph.cache_dir={cs.GRAPH_CACHE_DIR}",
                    f"+training.checkpoint.dirpath={cache_dir}/checkpoints",
                    "+wandb.mode=disabled",
                    "training.precision=32",
                ],
            )

        metrics = train(cfg)
    finally:
        os.chdir(prev_cwd)

    if update_golden:
        subset = {k: metrics[k] for k in GOLDEN_KEYS if k in metrics}
        missing = [k for k in GOLDEN_KEYS if k not in metrics]
        if missing:
            raise KeyError(
                "Some GOLDEN_KEYS not in trainer metrics after run; "
                f"missing={missing!r}, available={sorted(metrics)!r}"
            )
        golden_path.parent.mkdir(parents=True, exist_ok=True)
        golden_path.write_text(json.dumps(subset, indent=2, sort_keys=True) + "\n")
        return metrics

    if compare_to_golden:
        if not golden_path.is_file():
            raise FileNotFoundError(
                f"No golden file at {golden_path}; run with update_golden=True first "
                "or set UPDATE_CONFIG_DEMO_GOLDEN=1 when using pytest."
            )
        raw = json.loads(golden_path.read_text())
        golden = {k: v for k, v in raw.items() if not str(k).startswith("_")}
        if not golden:
            raise ValueError("Golden JSON is empty; run with update_golden=True first.")
        for key, expected in golden.items():
            if key not in metrics:
                raise AssertionError(
                    f"Metric {key!r} missing from run: keys={sorted(metrics)}"
                )
            got = float(metrics[key])
            exp = float(expected)
            if not _approx_equal(got, exp):
                raise AssertionError(f"{key}: got {got!r}, golden {exp!r}")

    return metrics


@pytest.mark.slow
@pytest.mark.slow_training
@pytest.mark.parametrize("config_name", sorted(DEMO_CONFIGS))
def test_config_demo_regression_matches_golden(
    tmp_path: Path, monkeypatch: Any, config_name: str
) -> None:
    golden_path = DEMO_CONFIGS[config_name]
    monkeypatch.chdir(REPO)
    os.environ.setdefault("WANDB_MODE", "disabled")
    os.environ.setdefault("WANDB_SILENT", "true")

    assert_demo_artifacts_present()

    update = os.environ.get("UPDATE_CONFIG_DEMO_GOLDEN", "").lower() in (
        "1",
        "true",
        "yes",
    )
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    if update:
        run_config_demo_regression(
            cache_dir,
            repo_root=REPO,
            update_golden=True,
            compare_to_golden=False,
            check_artifacts=False,
            config_name=config_name,
            golden_path=golden_path,
        )
        pytest.skip(
            f"Wrote {golden_path}; commit it and re-run without UPDATE_CONFIG_DEMO_GOLDEN"
        )
    if not golden_path.is_file():
        pytest.skip(
            f"No golden file at {golden_path}; run with UPDATE_CONFIG_DEMO_GOLDEN=1"
        )

    run_config_demo_regression(
        cache_dir,
        repo_root=REPO,
        update_golden=False,
        compare_to_golden=True,
        check_artifacts=False,
        config_name=config_name,
        golden_path=golden_path,
    )


if __name__ == "__main__":
    update = os.environ.get("UPDATE_CONFIG_DEMO_GOLDEN", "").lower() in (
        "1",
        "true",
        "yes",
    )
    with tempfile.TemporaryDirectory() as td:
        m = run_config_demo_regression(
            Path(td),
            update_golden=update,
            compare_to_golden=not update,
        )
    print(json.dumps(m, indent=2, sort_keys=True))
