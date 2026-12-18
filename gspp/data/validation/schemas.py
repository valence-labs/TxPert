"""
Pydantic schemas for validating AnnData .obs DataFrames at different pipeline stages.

The validation pipeline has distinct stages:
1. Onboarding: Raw h5ad files after initial formatting
2. Preprocessing: After standardization (_standardize_obs_format)
3. Caching: Before saving to cache (uses preprocessing schema)
4. Loading: After loading from cache (uses preprocessing schema)
"""

from pydantic import BaseModel, Field, field_validator, ConfigDict
from typing import Literal

from gspp.data.pert_labels import looks_like_a_control_name, split_pert_targets


class BaseObsSchema(BaseModel):
    """What every stage carries.

    ``is_control`` and ``batch_num`` live on the onboarding schemas rather than
    here: ``_standardize_obs_format`` consumes both, leaving ``control`` (0/1)
    and ``batch`` in their place, so a preprocessed frame does not have them.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)  # Allow pandas Series

    cell_line: str = Field(..., min_length=1, description="Cell type/line identifier")

    @field_validator("cell_line")
    @classmethod
    def cell_line_not_empty(cls, v):
        if not v or (isinstance(v, str) and v.strip() == ""):
            raise ValueError("cell_line cannot be empty")
        return v


class OnboardingObsSchema(BaseObsSchema):
    """The input contract: what a dataset must carry to be onboarded."""

    is_control: bool = Field(..., description="Whether this is a control sample")
    batch_num: str | int = Field(..., description="Experimental batch identifier")


class PreprocessedObsSchema(BaseObsSchema):
    """What ``_standardize_obs_format`` emits.

    ``control`` is declared before the fields whose validators consult it, so
    pydantic has validated it by the time they run.
    """

    control: Literal[0, 1] = Field(..., description="Control indicator (0 or 1)")
    condition: str = Field(..., description="Standardized condition")
    dose: str = Field(..., description="Dose encoding (e.g., '1+1' or '1')")
    batch: str | int = Field(..., description="Batch identifier")
    condition_name: str = Field(..., description="Full condition name")


class GeneticOnboardingObsSchema(OnboardingObsSchema):
    """Schema for genetic perturbation data after onboarding."""

    gene_name: str = Field(
        ..., min_length=1, description="Gene symbol for perturbation target"
    )

    @field_validator("gene_name")
    @classmethod
    def validate_gene_name(cls, v, info):
        """Validate gene_name format.

        ``is_control`` is the source of truth, so controls may be named however
        the dataset names them ("non-targeting", "control", "NTC", "DMSO", ...)
        and that name is carried through rather than rewritten. What is checked
        is consistency: a cell ``is_control`` says is perturbed may not carry a
        name that conventionally means "control".
        """
        if info.data.get("is_control"):
            return v
        if not v or not v.strip():
            raise ValueError("gene_name cannot be empty for non-control samples")
        if not split_pert_targets(v) or looks_like_a_control_name(v):
            raise ValueError(
                f"Non-control sample has the control label '{v}' in gene_name; "
                "is_control and gene_name disagree about which cells are controls"
            )
        return v


class GeneticPreprocessedObsSchema(PreprocessedObsSchema):
    """Schema for genetic data after preprocessing/standardization."""

    gene_name: str = Field(..., description="Perturbation target(s)")

    @field_validator("condition")
    @classmethod
    def validate_condition_format(cls, v, info):
        """Validate condition is 'ctrl', 'GENE+ctrl' or a combination 'A+B'.

        A combination names its targets and carries no '+ctrl', so requiring
        that suffix of every perturbed cell would reject every combinatorial
        dataset.
        """
        if info.data.get("control") == 1:
            if v != "ctrl":
                raise ValueError(
                    f"Control samples must have condition='ctrl', got '{v}'"
                )
            return v

        targets = split_pert_targets(v)
        if not targets:
            raise ValueError(
                f"Non-control condition must name a perturbation target, got '{v}'"
            )
        if len(targets) == 1 and not v.endswith("+ctrl"):
            raise ValueError(
                f"Single perturbation must be written 'GENE+ctrl', got '{v}'"
            )
        return v

    @field_validator("dose")
    @classmethod
    def validate_dose_format(cls, v):
        """Validate dose follows '+' separated format."""
        parts = v.split("+")
        if not all(p.isdigit() for p in parts):
            raise ValueError(f"Dose must be '+' separated integers, got '{v}'")
        return v


class SplitConfigSchema(BaseModel):
    """Schema for train/test/val splits."""

    train: list[str] = Field(..., min_length=1, description="Training conditions")
    test: list[str] = Field(..., min_length=1, description="Test conditions")
    val: list[str] = Field(..., min_length=1, description="Validation conditions")

    @field_validator("train", "test", "val")
    @classmethod
    def no_duplicates(cls, v):
        """Ensure no duplicate conditions within a split."""
        if len(v) != len(set(v)):
            duplicates = [x for x in v if v.count(x) > 1]
            raise ValueError(f"Duplicate conditions found: {set(duplicates)}")
        return v

    def model_post_init(self, __context):
        """Validate no overlap between splits."""
        train_set = set(self.train)
        test_set = set(self.test)
        val_set = set(self.val)

        train_test_overlap = train_set & test_set
        train_val_overlap = train_set & val_set
        test_val_overlap = test_set & val_set

        if train_test_overlap:
            raise ValueError(f"Train/test overlap: {train_test_overlap}")
        if train_val_overlap:
            raise ValueError(f"Train/val overlap: {train_val_overlap}")
        if test_val_overlap:
            raise ValueError(f"Test/val overlap: {test_val_overlap}")


class SubgroupSchema(BaseModel):
    """Schema for subgroup splits (combo perturbations)."""

    class SubgroupDetail(BaseModel):
        combo_seen0: list[str] = Field(default_factory=list)
        combo_seen1: list[str] = Field(default_factory=list)
        combo_seen2: list[str] = Field(default_factory=list)
        unseen_single: list[str] = Field(default_factory=list)

    test_subgroup: SubgroupDetail
    val_subgroup: SubgroupDetail
