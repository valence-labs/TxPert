"""Every shipped config must compose.

Hydra composes the config inside ``main.train`` before anything is loaded, so a
config that cannot be composed fails the run immediately -- and an example
config that cannot start is worse than no example at all.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

REPO = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO / "configs"
CONFIG_NAMES = sorted(p.stem for p in CONFIG_DIR.glob("config-*.yaml"))


@pytest.mark.parametrize("config_name", CONFIG_NAMES)
def test_config_composes(config_name: str):
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
        cfg = compose(config_name=config_name)
    assert "datamodule" in cfg


def test_there_are_configs_to_check():
    """Guard against the glob silently matching nothing."""
    assert len(CONFIG_NAMES) > 5


# Command lines quoted in the docs, as (config_name, overrides). A doc command
# that Hydra rejects is a broken example, and Hydra rejects "+key=value" when the
# key already exists just as surely as "key=value" when it does not.
DOCUMENTED_COMMANDS = [
    # docs/GENERIC_DATA_ONBOARDING.md, "Running"
    (
        "config",
        [
            "datamodule.data_paths=[/path/a.h5ad,/path/b.h5ad]",
            "datamodule.train_cell_types=[K562]",
            "datamodule.test_cell_type=K562",
            "datamodule.obsm_key=raw",
        ],
    ),
    # docs/GENERIC_DATA_ONBOARDING.md, "Datasets with combinations"
    (
        "config-norman",
        [
            "datamodule.data_paths=[/path/norman.h5ad]",
            "datamodule.combo_gene_test_fraction=0.167",
            "datamodule.combo_test_fraction=0.25",
        ],
    ),
]


@pytest.mark.parametrize("config_name,overrides", DOCUMENTED_COMMANDS)
def test_documented_overrides_compose(config_name: str, overrides: list):
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
        cfg = compose(config_name=config_name, overrides=overrides)
    assert cfg.datamodule.datasource == "generic"


def test_config_headers_name_a_config_that_exists():
    """The "Run from repo root:" line in a config header must name a real config."""
    import re

    bad = []
    for path in sorted(CONFIG_DIR.glob("config-*.yaml")):
        head = path.read_text().split("\n\n", 1)[0]
        for name in re.findall(r"--config-name=([\w-]+)", head):
            if not (CONFIG_DIR / f"{name}.yaml").exists():
                bad.append(f"{path.name} -> {name}")
    assert not bad, f"config headers name configs that do not exist: {bad}"


def test_readme_documents_exactly_the_modes_main_accepts():
    """The mode table in the README must match what main.py dispatches on.

    A rename that updates one and not the other leaves a documented mode that
    errors, or a working mode nobody knows about. Both have happened here:
    this mode was called "retrain", which the docs also use to mean "train
    from scratch on your data" -- a different thing entirely.
    """
    import re

    main_src = (REPO / "main.py").read_text()
    dispatched = set(re.findall(r'cfg\.mode\s*==\s*"(\w+)"', main_src))
    dispatched |= {
        m
        for group in re.findall(r"cfg\.mode\s+in\s+\(([^)]*)\)", main_src)
        for m in re.findall(r'"(\w+)"', group)
    }

    readme = (REPO / "README.md").read_text()
    table = re.search(r"\| `mode` \|.*?\|---\|---\|\n(.*?)\n\n", readme, re.S)
    assert table, "README has no mode table"
    documented = set(re.findall(r"^\| `(\w+)` \|", table.group(1), re.M))

    assert documented == dispatched, (
        f"README documents {sorted(documented)}, main.py dispatches on "
        f"{sorted(dispatched)}"
    )
