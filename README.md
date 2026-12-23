# TxPert
A model for graph-supported perturbation prediction with transcriptomic data.

## Installation

Dependencies are managed with **[uv](https://docs.astral.sh/uv/)** and the committed **`uv.lock`**. Use **Python 3.12** (see `.python-version`).

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # or: pip install uv
git clone git@github.com:valence-labs/TxPert.git
cd TxPert
uv sync
```

This creates `.venv/` and installs the project together with every package pinned in `uv.lock`. That includes PyTorch 2.6 and the PyTorch Geometric extension wheels built for CUDA 12.4. Every package comes from public indexes (PyPI, the PyTorch wheel index, and the PyG wheel index).

Run commands with `uv run`, or activate the environment first:

```bash
uv run python main.py --config-name=config-demo
# or
source .venv/bin/activate && python main.py --config-name=config-demo
```

**GPU / platform notes:** the committed `uv.lock` resolves one environment: Linux with CUDA 12.4. For a different platform or torch build, adjust `pyproject.toml`, then run `uv lock` and `uv sync` on that machine.

**uv cache:** uv keeps its cache in your home directory by default. On clusters where the home directory is on a different filesystem from the repository, uv can't hard-link files from the cache. Set `UV_CACHE_DIR` to a directory on the same filesystem as the repository, e.g. `export UV_CACHE_DIR=$(pwd)/.cache`.

## Quick start (synthetic demo data)

`configs/config-demo.yaml` trains a small model on synthetic data in `data/demo/source/`. The demo data is tracked in git; `scripts/make_demo_data.py` regenerates it.

```bash
uv run python main.py --config-name=config-demo
```

## Data

TxPert trains on your own `.h5ad` files through the **generic** data path. There
is no dataset registry and no built-in dataset keys: you say which files to read
and which `cell_line` labels in them are train and test.

```bash
uv run python main.py --config-name=config \
  '++datamodule.data_paths=[/path/a.h5ad,/path/b.h5ad]' \
  'datamodule.train_cell_types=[K562]' datamodule.test_cell_type=K562
```

The input columns, the knowledge-graph coverage check, split options (including
combinatorial perturbations) and caching are described in
[`docs/GENERIC_DATA_ONBOARDING.md`](docs/GENERIC_DATA_ONBOARDING.md).

### Public screens
The paper's benchmarks are public genetic perturbation screens, which you can
onboard the same way after downloading them:

- `K562` and `RPE1` from [Replogle et al. (2022)](https://pubmed.ncbi.nlm.nih.gov/35688146/)
- `hepg2` and `jurkat` from [Nadig et al. (2025)](https://www.nature.com/articles/s41588-025-02169-3)
- the [Norman et al. (2019)](https://www.science.org/doi/10.1126/science.aax4438) combinatorial screen (GEO `GSE133344`), see [`configs/config-norman.yaml`](configs/config-norman.yaml)
- [Adamson et al. (2016)](https://pubmed.ncbi.nlm.nih.gov/27984733/) and Dixit et al. (2016)

**These runs will not reproduce the paper's numbers.** The paper's models were
trained on data preprocessed with the GEARS metadata tables, the published
splits and an HVG selection that transformed the data twice; the generic path
computes its own splits (unless you pass `datamodule.split_path`), selects HVGs
on the single-log data, and filters without those tables. For numbers that do
reproduce exactly, use the [released checkpoints and data](#released-checkpoints).

Generic preprocessing follows GEARS
([notebook](https://github.com/yhr91/GEARS_misc/blob/main/data/preprocessing/Replogle_2022_preprocess.ipynb))
and CausalBench: it keeps perturbations with a differential-expression signal,
normalizes library size to 4000 counts, applies log1p, and selects highly
variable genes (5000 by default).

- **Cross-cell-line runs:** each cell line is processed separately first. HVGs are then chosen from the intersection of the test cell line's HVGs and the genes measured in all training cell lines.
- **Differential expression:** for evaluation, DE genes are computed per cell line. Perturbed cells are compared against control cells.

### Knowledge graphs
Three graph types are built in: `string`, `go_top_50` and `dense`. `go_top_50`
ships with the repository; `string` is read from `$GSP_BASE_PATH/graphs/`, whose
layout is described in [`docs/PATH_SETUP.md`](docs/PATH_SETUP.md). You can
dynamically use your own graphs via command line or config file, see
[`docs/GRAPH_REGISTRATION.md`](docs/GRAPH_REGISTRATION.md).

## Running experiments

Every config under `configs/` carries a `data_paths` placeholder; point it at
your files, or override it on the command line as above.

Runs log to [Weights & Biases](https://wandb.ai). Each config has a `wandb`
block giving the run name and project; change them to your own, or run without
an account:

```bash
WANDB_MODE=disabled uv run python main.py --config-name=config
```

```bash
uv run python main.py --config-name=config               # GAT on STRINGdb, unseen perturbations
uv run python main.py --config-name=config-x-cell        # unseen cell line
uv run python main.py --config-name=config-exphormer-mg  # Exphormer, multi-graph (STRINGdb + GO)
uv run python main.py --config-name=config-norman        # combinatorial perturbations
```

The test cell line is set with `datamodule.test_cell_type` and the training
cell lines with `datamodule.train_cell_types`; both name values of the
`cell_line` column in your files. Any parameter can be overridden on the command
line through [Hydra](https://hydra.cc/docs/intro/), e.g.
`datamodule.batch_size=32`.

The paper's best models use additional proprietary knowledge graphs, which
aren't part of this release. Multi-graph configs here use public graphs only, so
their results will differ from the paper.

`mode` selects what a run does:

| `mode` | |
|---|---|
| `train` | train from scratch, then evaluate (the default in every config) |
| `resume` | continue an interrupted run from `checkpoint_path`, restoring the optimizer and epoch counter |
| `test` | evaluate a trained checkpoint, no training |
| `predict` | write predictions to disk instead of evaluating them; see [Saving predictions](#saving-predictions) |
| `baseline` | run a baseline model, no training |

```bash
uv run python main.py checkpoint_path=<path/to/checkpoint> mode=test
```

To train or run inference with a released checkpoint on your own data, see
[`docs/PRETRAINED_ON_NEW_DATA.md`](docs/PRETRAINED_ON_NEW_DATA.md).

### Baselines
The **general baseline** predicts the mean control expression of the test cell line plus the mean perturbation-specific delta seen across the training cell lines. For perturbations not seen in training, it falls back to the global delta.
```bash
uv run python main.py --config-name=config-baseline
```

The **split-half experimental reproducibility** baseline predicts the perturbation mean of a random subsample of _test_ cells (e.g. 50%) from the other _test_ cells for a given perturbation:
```bash
uv run python main.py --config-name=config-baseline model.model_type=experimental_baseline +model.test_seen=0.5
```

### Development and debugging
- `datamodule.debug=True` bypasses the preprocessing cache: the dataset is rebuilt from the h5ads and the result is not written back. Useful while changing preprocessing parameters, slower otherwise.
- `training.epochs=1 training.check_val_every_n_epoch=1` keeps training to a minimum.

## Released checkpoints
The checkpoints and preprocessed K562 data released with the paper ([Zenodo record 15420279](https://zenodo.org/records/15420279)) have one config each under `configs/pretrained/`:

| Config | Task | Model |
|---|---|---|
| `pretrained/K562_unseen_pert_gat` | unseen perturbations, K562 | GAT, STRING |
| `pretrained/K562_unseen_pert_exphormer` | unseen perturbations, K562 | Exphormer, STRING |
| `pretrained/K562_unseen_pert_exphormer_mg` | unseen perturbations, K562 | Exphormer, STRING + GO |
| `pretrained/K562_unseen_cell_gat` | K562 as unseen cell line (trained on RPE1, HepG2, Jurkat) | GAT, STRING |
| `pretrained/K562_unseen_pert_baseline`, `pretrained/K562_unseen_cell_baseline` | as above | mean baseline |

```bash
uv run python main.py --config-name=pretrained/K562_unseen_pert_gat
```
evaluates the checkpoint on its test split. The data and checkpoints (~2.7 GB download, ~11 GB extracted) are fetched on first use into `$TXPERT_PUBLIC_DATA_DIR` (default `$GSP_BASE_PATH/public_release`); once present, nothing is downloaded. The released data is loaded as is via `datamodule.datasource: preprocessed` (one ready-made h5ad plus a fixed split via `split_path`), with the GEARS perturbation vocabulary that the checkpoints were trained with.

To apply a released checkpoint to **your own data**, the data has to be aligned to the checkpoint's fixed gene set, normalization and perturbation vocabulary first; this is different from onboarding a dataset for training. See [`docs/PRETRAINED_ON_NEW_DATA.md`](docs/PRETRAINED_ON_NEW_DATA.md).

### Saving predictions
```bash
uv run python main.py --config-name=pretrained/K562_unseen_pert_gat mode=predict save_dir=<dir>
```
Same as `mode=test`, except that it writes the predictions to disk instead of
scoring them. This also works with `checkpoint_path=...` for any other trained
model. `save_dir` defaults to a `predictions/<dataset id>` folder under the
cache directory.

The results are saved twice: once close to how the model handles them, and once
as AnnData for convenience and familiarity.

`test_results.pkl` is a pickled dict with one row per test cell:

- `base_state`: normalized control expression
- `output`: predicted normalized perturbed expression
- `ground_truth`: ground truth normalized perturbed expression
- `pert_idxs`: perturbation indices in the graph
- `pert_cond_names`: the full cell type and perturbation conditioned on, e.g. `K562_SMG5+ctrl_1+1`
- `cell_types`: cell type or line, as appropriate
- `experimental_batches`: batch id (gem group, plate, and so on)

`test_predictions.h5ad`, `test_ground_truth.h5ad` and `test_controls.h5ad` hold
the same three expression matrices as AnnData. Their `obs` carries
`pert_cond_names`, `cell_types` and `experimental_batches` from above, plus a
boolean `control` column distinguishing control from non-control cells as in the
input.

These generally do **not** match the observation ordering of the input file --
they are the test split only, a subset of the total -- which is why all three
are exported: they are row-aligned with each other, so they can be compared
directly.

## Code structure
- **Predictor** (`gspp.predictor.PertPredictor`): the LightningModule. It handles training, testing and logging, and instantiates the model.
- **Graphs** (`gspp.data.graphmodule.GSPGraph`): builds gene-gene graphs, the model's inductive bias, from the configured sources. The `graph` section of the config controls edge filtering, e.g. by weight threshold, percentile, or `top_k` per target gene.
- **Model** (`gspp.models.txpert.TxPert`): a model with two parts:
  - a basal-state (control) model, from `gspp.models.basal_state_models`
  - a perturbation model, from `gspp.models.pert_models`

  To add a new perturbation model, implement it under `gspp/models/pert_models/` and register it in `PERT_MODEL_DICT` in `gspp/models/txpert.py`. New control models are added the same way, through `BASAL_STATE_MODEL_DICT`.
- **Data** (`gspp.data.datamodule.PertDataModule`): loading, preprocessing, caching and splits. The generic onboarding path lives in `gspp.data.generic`.

The Python package is called `gspp` for historical reasons.

## Development

```bash
uv sync --extra dev
uv run pytest                 # full suite
CI=1 uv run pytest            # what CI runs (skips the long training tests)
uv run pre-commit install     # formatting / linting on commit
```

Some tests compare against golden files. Determinism tests may need `CUBLAS_WORKSPACE_CONFIG=:4096:8` on CUDA. To refresh the golden files after an intentional model change:
```bash
UPDATE_CONFIG_DEMO_GOLDEN=1 uv run pytest tests/test_config_demo_regression.py
UPDATE_STATE_MATCHING_GOLDEN=1 uv run pytest tests/test_state_matching.py
```

Onboarded data is validated against the pydantic schemas on every run. Turn it off with `datamodule.use_validation=false`; see [`docs/DATA_VALIDATION.md`](docs/DATA_VALIDATION.md).

## Changelog
- May 2025: initial release (inference with checkpoints)
- 2026: full training code and generic data onboarding

## Acknowledgements
TxPert was inspired by [GEARS](https://www.nature.com/articles/s41587-023-01905-6),
and parts of the preprocessing in `gspp/data/data_utils.py` are adapted from the
[GEARS repository](https://github.com/snap-stanford/GEARS) (see the function-level
docstrings there). The released checkpoints were trained with the GEARS
perturbation vocabulary and published splits.

## License
This work, including the released checkpoints, is licensed under the
[Recursion Non-Commercial End User License Agreement](./license.pdf). The
released datasets carry their own licenses; see the
[Zenodo record](https://zenodo.org/records/15420279).
