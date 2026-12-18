# Applying a released checkpoint to new data

**Consider onboarding and retraining instead**
([GENERIC_DATA_ONBOARDING.md](GENERIC_DATA_ONBOARDING.md)). TxPert's result is
that graph priors predict unseen *perturbations* well; applying a frozen
checkpoint to an unseen *dataset* is far less explored and less competitive,
because conditions, timing and batch effects that TxPert learns implicitly
within a dataset are simply absent across datasets. These instructions exist for
completeness and exact checkpoint comparison, not as a recommended path.

Onboarding (the generic path,
[GENERIC_DATA_ONBOARDING.md](GENERIC_DATA_ONBOARDING.md)) trains a new model, and
the pipeline picks the genes, normalization and perturbation vocabulary from your
data. A released checkpoint (see [Released checkpoints](../README.md#released-checkpoints))
has all of these fixed already, and **your data must be brought into its
coordinate system**:

| Fixed by the checkpoint | Single-cell-line checkpoints (`K562_unseen_pert_*`) | Cross-cell-line checkpoint (`K562_unseen_cell_gat`) |
|---|---|---|
| Expression genes, **in this order** | the 5000 `var_names` of `K562_single_cell_line/de_adata_test.h5ad` | the 3352 `var_names` of `K562_cross_cell_lines/de_adata_test.h5ad` |
| Expression values | `normalize_total` + `log1p` (natural log); see [Normalization](#3-normalize-do-not-select-genes) | same |
| Perturbation vocabulary | 9853 gene symbols of `data/gears_gene_set.csv` + control | same |
| Knowledge graph | as in its config (`configs/pretrained/<name>.yaml`) | same |
| What it was trained on | K562 only; the K562 perturbations in its split's `train`/`val` | RPE1, HepG2, Jurkat; K562 held out |

The checkpoints store **no gene names**. Data with the right number of genes in a different order or
with a different gene selection runs without any error and silently produces meaningless
predictions. The below is critical and the responsibility of the user.

## Which checkpoint

- **New perturbations, K562 cells:** `K562_unseen_pert_{gat,exphormer,exphormer_mg}`.
  The basal-state encoder has only seen K562 controls. Applying these to another
  cell type is out of distribution.
- **Another cell type:** `K562_unseen_cell_gat`. It has no basal-state encoder: it
  predicts a perturbation delta that is added to the matched control expression.
  It was trained for a cell line it has not seen (K562 held out), i.e. the paper's
  unseen-cell-line setting. It produces a fixed set of 3352 genes and uses the GEARS vocabulary.

## Steps

### 1. Get the reference gene list

Run any pretrained config once (or `python -c "from gspp.public_data import
ensure_public_data; ensure_public_data()"`) to download the released data, then use
`$TXPERT_PUBLIC_DATA_DIR/<task>/de_adata_test.h5ad` as the reference
(`<task>` = `K562_single_cell_line` or `K562_cross_cell_lines`, matching the
checkpoint).

### 2. Format `obs`

The `preprocessed` datasource reads the h5ad as is, so `obs` must already use the
released column conventions (not the generic path's `gene_name`/`is_control`/`batch_num`):

| `obs` column | content |
|---|---|
| `condition` | `"<SYMBOL>+ctrl"` for a single perturbation, `"<A>+<B>"` for a double, `"ctrl"` for controls |
| `control` | `1` for control cells, `0` otherwise |
| `batch` | experimental batch; controls are matched to perturbed cells per batch, so every batch needs controls |
| `cell_line` | cell-line label; must equal `test_cell_type` (and `train_cell_types`) in the config |
| `condition_name` | `"<cell_line>_<condition>_1+1"`, e.g. `K562_SMG5+ctrl_1+1`; for controls **`"<cell_line>_ctrl_1"`** (DE genes are ranked against this group; `<cell_line>_ctrl_1+1` fails) |

Perturbation symbols must be in `data/gears_gene_set.csv`. Conditions with any
symbol outside it are **dropped**, with a brief log line
(`Filtered out the following perturbations: [...]`). On the released K562 data
itself this drops `C7orf26`, `C14orf178`, `RPS10-NUDT3`, `SEM1` and `FAU`. Map
aliases or renamed genes to the symbols used there before you start. A symbol that is
not listed there is not recognised, even if it is a valid HGNC symbol.

### 3. Normalize, do not select genes

Start from raw counts. Normalize **over all genes** to the checkpoint's scale 
(4000 for checkpoints provided at publication time), then log-transform:

```python
sc.pp.normalize_total(adata, target_sum=4000)
sc.pp.log1p(adata)
```

Do **not** run highly-variable-gene selection, as the gene set comes from the
checkpoint (next step). 

### 4. Align genes to the checkpoint

Gene identifiers must be the same as the reference `var_names` (HGNC symbols; map
Ensembl IDs first) and unique.

```python
import anndata as ad


def align_to_checkpoint(adata, reference_h5ad):
    """Reorder adata's genes to the checkpoint's; every checkpoint gene must be present."""
    ref = ad.read_h5ad(reference_h5ad, backed="r")
    genes = ref.var_names.copy()
    ref.file.close()
    if not adata.var_names.is_unique:
        raise ValueError("var_names must be unique gene symbols")
    missing = genes.difference(adata.var_names)
    if len(missing):
        raise ValueError(
            f"{len(missing)}/{len(genes)} checkpoint genes are missing (e.g. {list(missing[:5])}). "
            "Pre-trained checkpoints should not be used without all genes they were trained on; "
            "onboard and retrain on your data instead."
        )
    aligned = adata[:, genes].copy()
    aligned.var["gene_name"] = genes
    return aligned
```

Genes your data has beyond the checkpoint's are dropped. The checkpoints were never
trained to handle missing genes, so if any are missing, retrain instead
([GENERIC_DATA_ONBOARDING.md](GENERIC_DATA_ONBOARDING.md)).

### 5. Split

For inference only on entirely distinct data (new dataset, new perturbations), 
put every perturbation into `test`:

```python
import pickle
from pathlib import Path

conds = sorted(set(adata.obs.loc[adata.obs["control"] == 0, "condition"]))
splits = Path("my_data/splits")
splits.mkdir(parents=True, exist_ok=True)
pickle.dump({"train": [], "val": [], "test": conds}, open(splits / "train_test_split.pkl", "wb"))
pickle.dump(
    {"test_subgroup": {"unseen_single": conds}, "val_subgroup": {"unseen_single": []}},
    open(splits / "subgroup.pkl", "wb"),
)
```

Perturbations that are in the checkpoint's own training split
(`$TXPERT_PUBLIC_DATA_DIR/<task>/splits/train_test_split.pkl`, keys `train`/`val`)
are not unseen for the model. If these overlap with perturbations in your data, you'll
want to adjust the snippet above to reflect the original `train` and `val` categories,
covering any identifier conversion and intersections as necessary.

### 6. Run

Use the matching pretrained config and point it at your files. Set file and `cell_line`
names accordingly:

```bash
python main.py --config-name=pretrained/K562_unseen_cell_gat \
    'datamodule.data_paths=[my_data/aligned.h5ad]' \
    datamodule.split_path=my_data/splits \
    datamodule.test_cell_type=MY_CELL_TYPE 'datamodule.train_cell_types=[MY_CELL_TYPE]' \
    mode=predict save_dir=my_data/predictions
```

## Checklist

- [ ] Checkpoint chosen for the setting (new perturbations in K562 vs. another cell type)
- [ ] `obs` columns as in step 2; every batch has controls
- [ ] Perturbation symbols checked against `data/gears_gene_set.csv`; the "Filtered out" log line inspected
- [ ] Normalized over all genes (`normalize_total` + `log1p`), no HVG selection
- [ ] Genes aligned to the checkpoint's reference `var_names`; all of them present
- [ ] Perturbations from the checkpoint's training split identified
