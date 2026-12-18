# Data Validation in TxPert

Pydantic schemas check data format at pipeline stages. Validation is opt-in and
off by default.

## Running it

On the datamodule, which validates as it loads:

```python
PertDataModule(..., use_validation=True)
```

Or directly on an object you have in hand:

```python
from gspp.data.validation.validators import (
    validate_onboarding_data, validate_preprocessed_data, validate_splits,
)

validate_onboarding_data(adata)    # raw, after formatting
validate_preprocessed_data(adata)  # after _standardize_obs_format
validate_splits(train_conditions, test_conditions, val_conditions)
```

`validate_splits` checks that no split is empty, none repeats a condition, and
none overlaps another.

Validators sample 1000 rows by default. For all rows, or to collect every error
instead of raising on the first:

```python
from gspp.data.validation.validators import ObsDataFrameValidator
from gspp.data.validation.schemas import GeneticPreprocessedObsSchema

validator = ObsDataFrameValidator(GeneticPreprocessedObsSchema, sample_size=0)
is_valid, errors = validator.validate(adata.obs, raise_on_error=False)
```

## Expected Schemas

### Genetic perturbations

Onboarding: `gene_name` (str, non-empty), `is_control` (bool), `cell_line` (str,
non-empty), `batch_num` (str or int). `is_control` marks the controls, so their
`gene_name` may be whatever the dataset calls them; what is rejected is a cell
marked not-control whose `gene_name` names no perturbation target.

After preprocessing, additionally: `condition` — `"ctrl"` for a control,
`"GENE+ctrl"` for a single perturbation, `"A+B"` for a combination (which names
its targets and carries no `+ctrl`) — `dose` (`+`-separated integers, e.g.
`"1+1"`), `control` (0/1, matching `is_control`), `batch`, `condition_name`.

Schemas live in `gspp/data/validation/schemas.py`.
