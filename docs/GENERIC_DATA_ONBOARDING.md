# Onboarding your own data (generic path)

The **generic** data path lets you train/test on your own genetic
perturbation datasets by pointing at explicit `.h5ad` files — no dataset
registry, no per-dataset metadata tables, no gears gene-set membership. It is
for genetic perturbations (knockdown, knockout, overexpression).

Select it with `datamodule.datasource: generic`.

This is for **training** on your data. To run a released (pretrained) checkpoint on
new data instead, see [PRETRAINED_ON_NEW_DATA.md](PRETRAINED_ON_NEW_DATA.md): the
checkpoint fixes genes, normalization and perturbation vocabulary, and the data must be
aligned to them.

## Input data requirements

Provide one or more `.h5ad` files. Files and cell lines are decoupled: a file may
contain several cell lines and a cell line may span files — cells are grouped by
`obs['cell_line']`.

Each file must have:

| `obs` column | meaning |
| --- | --- |
| `gene_name` | perturbed gene(s) per cell (**HGNC symbol**); a combination is written `A+B` |
| `is_control` | bool; `True` for control cells. Controls may keep any `gene_name` label |
| `batch_num`  | experimental batch |
| `cell_line`  | cell-line label (also accepts `cell_type`) |

### Combinatorial perturbations

A cell perturbed in several genes carries every target in `gene_name`, joined by
`+` (the GEARS convention), e.g. `MAPK1+DUSP9`. Order does not matter: `A+B` and
`B+A` become one condition. A single perturbation may be written `A` or `A+ctrl`.

Labels must be converted so that ID-choice is self consistent across data and
graphs, and to use `+` as a separator (Norman et al. 2019, for example, uses `A_B`).

`var` must carry gene symbols (a `gene_name` column, or usable `var_names`).
`X` should be **raw counts** — normalization (`normalize_total` + `log1p`) is done
internally.

### Gene symbols must match the knowledge graph

Perturbations are represented as nodes in the knowledge graph(s) you configure
(e.g. `go_top_50`, `string`). At startup the run reports coverage — the fraction
of your perturbation symbols found in the configured graph gene universe — and:

- **errors** if `< 5%` match (usually wrong symbols, organism, or ID type),
- **warns** if `5–50%` (results will be degraded),
- proceeds quietly otherwise.

Use current HGNC symbols consistent with the graphs you run.

## Configuration

```yaml
datamodule:
  datasource: generic
  data_paths:                      # explicit .h5ad paths
    - /path/to/dataset_a.h5ad
    - /path/to/dataset_b.h5ad
  train_cell_types: [K562, hepg2]  # cell-line labels present in obs['cell_line']
  test_cell_type: jurkat           # held out -> cross-cell (unseen cell line)
  # single-cell-line (unseen-perturbation): set test_cell_type to a train cell line
  # val_cell_type: <optional>
  combine_strategy: intersect      # intersect | impute_zero | impute_lowest
  hvg_number: 5000
  target_sum: 4000
  min_cells: 25                    # drop perts with fewer cells
  min_de_genes: 50                 # keep perts with >= this many DEGs (scanpy)
  pert_effect_filter: null         # knockdown | overexpression | null (off)
  min_pert_effect: 0.30            # required relative change in the target
  obsm_key: raw
  # split_path: /path/to/splits.pkl   # optional; see Splits below

graph:
  cache_dir: /path/to/graph/cache
  feat_types: []
  graph_cfg:
    g1: { graph_type: go_top_50, reduce2perts: true }
```

Further filtering for effect and sufficient representation is automated and not
part of data onboarding.

`pert_effect_filter` drops perturbations whose target genes did not move by
`min_pert_effect` (30% by default): `knockdown` for CRISPRi, `overexpression`
for CRISPRa, `null` to keep every perturbation. CRISPR knockout screens usually
want `null`, since a frameshifted transcript need not be degraded. A combination
is kept only when every one of its genes responded.

It is off by default. To find the right setting, run once with `null` and read
the reported median target change — negative means knockdown, positive means
activation:

```
perturbation-effect filter (off, minimum 30% change): 230 perturbations
evaluable, median target change -78%
```

## Running

```bash
uv run python main.py \
  'datamodule.data_paths=[/path/a.h5ad,/path/b.h5ad]' \
  'datamodule.train_cell_types=[K562]' datamodule.test_cell_type=K562 \
  datamodule.obsm_key=raw
```

The processed dataset is cached under `datamodule.cache_dir` keyed by the data paths and
preprocessing parameters (`min_cells`/`min_de_genes`/`pert_effect_filter`/
`min_pert_effect` included),
so changing those invalidates the cache.

## Splits

Train/val/test perturbation splits are **computed by default** (seeded split over
conditions). To reuse a fixed split, save `(condition_group, subgroup)` with
`joblib` and pass its path as `datamodule.split_path`:

```python
import joblib
joblib.dump((dm.condition_group, dm.subgroup), "splits.pkl")
```

`split_path` also accepts a **directory** holding GEARS-format
`train_test_split.pkl` and `subgroup.pkl`, so the published GEARS splits (e.g. the
Norman ones) can be used as they are.

### Datasets with combinations

When any condition names more than one gene, the computed split holds out whole
genes and whole combinations, instead of combinatoric conditions, and reports the
test conditions in the GEARS subgroups:

```bash
uv run python main.py --config-name=config-norman \
  'datamodule.data_paths=[/path/norman.h5ad]' \
  datamodule.combo_gene_test_fraction=0.167 datamodule.combo_test_fraction=0.25
```

| subgroup | meaning |
| --- | --- |
| `unseen_single` | a single perturbation whose gene was held out |
| `combo_seen0` / `combo_seen1` / `combo_seen2` | a combination, by how many of its genes appear in a training condition |
| `unseen_cell` | cross-cell-line runs: a condition seen in training, but not for the test cell line |

Raise `datamodule.combo_gene_test_fraction` to grow `unseen_single` and
`combo_seen0`, `datamodule.combo_test_fraction` to grow `combo_seen2`; lower them
to shrink those. Neither is `test_size`. A warning is logged for any subgroup
below five conditions.

Datasets of single perturbations keep the condition-wise split, with the
`unseen_cell` / `unseen_cell_pert` subgroups.

