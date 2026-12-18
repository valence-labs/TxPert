"""
Validator utilities for AnnData .obs DataFrames.

Provides wrapper classes and helper functions to validate DataFrames
against Pydantic schemas.
"""

from typing import Type
import pandas as pd
from pydantic import ValidationError
from loguru import logger

from gspp.constants import CONTROL, GENE_NAME, IS_CONTROL
from gspp.data.validation.schemas import (
    BaseObsSchema,
    GeneticOnboardingObsSchema,
    GeneticPreprocessedObsSchema,
    SplitConfigSchema,
)


class ObsDataFrameValidator:
    """Validator for AnnData .obs DataFrames."""

    def __init__(self, schema: Type[BaseObsSchema], sample_size: int = 1000):
        """
        Args:
            schema: Pydantic schema class to validate against
            sample_size: Number of rows to sample for validation (0 = all rows)
        """
        self.schema = schema
        self.sample_size = sample_size

    def validate(
        self, df: pd.DataFrame, raise_on_error: bool = True
    ) -> tuple[bool, list[str]]:
        """
        Validate DataFrame against schema.

        Args:
            df: DataFrame to validate
            raise_on_error: If True, raise exception on first error.
                           If False, collect all errors and return.

        Returns:
            (is_valid, error_messages)
        """
        # Sample if dataset is large
        if self.sample_size > 0 and len(df) > self.sample_size:
            sample_df = df.sample(n=self.sample_size, random_state=42)
            logger.info(
                f"Validating sample of {self.sample_size} rows (out of {len(df)} total)"
            )
        else:
            sample_df = df

        errors = []

        # Validate each row
        for idx, row in sample_df.iterrows():
            try:
                self.schema(**row.to_dict())
            except ValidationError as e:
                error_msg = f"Row {idx}: {e}"
                if raise_on_error:
                    raise ValueError(error_msg) from e
                else:
                    errors.append(error_msg)

        is_valid = len(errors) == 0

        if not is_valid:
            logger.warning(
                f"Validation failed with {len(errors)} errors (sampled {len(sample_df)} rows)"
            )
        else:
            logger.success(f"Validation passed for {len(sample_df)} rows")

        return is_valid, errors

    def validate_or_warn(self, df: pd.DataFrame) -> bool:
        """Validate and log warnings instead of raising errors."""
        is_valid, errors = self.validate(df, raise_on_error=False)

        if not is_valid:
            logger.warning("Data validation warnings:")
            for error in errors[:10]:  # Show first 10 errors
                logger.warning(f"  {error}")
            if len(errors) > 10:
                logger.warning(f"  ... and {len(errors) - 10} more errors")

        return is_valid


def _control_mask(df: pd.DataFrame) -> pd.Series:
    """Which rows are controls, from whichever column this stage uses.

    Onboarding carries ``is_control`` (bool); preprocessing consumes it and
    leaves ``control`` (0/1). Written out here rather than imported from
    ``data_utils``, which calls ``warnings.filterwarnings("ignore")`` at import
    and would silence the caller's warnings process-wide.
    """
    try:
        if IS_CONTROL in df.columns:
            return df[IS_CONTROL].astype(bool)
        if CONTROL in df.columns:
            return df[CONTROL].astype(int).astype(bool)
    except (TypeError, ValueError):
        # A control column of NaN or "invalid" cannot be read as a mask. The
        # row validator reports that; these functions only ever warn, so do
        # not turn it into an exception out of validate_preprocessed_data.
        return None
    return None


def check_control_labels_are_distinct(
    df: pd.DataFrame, pert_col: str = GENE_NAME
) -> list[str]:
    """Labels carried by both control and perturbed rows.

    A row-level schema cannot see this: every row is individually well formed.
    But a label on both sides means the two columns disagree about which cells
    are controls, and the controls would be averaged into that perturbation,
    pulling its mean towards the control mean and hiding a real effect.
    """
    is_control = _control_mask(df)
    if is_control is None or pert_col not in df.columns:
        return []  # nothing to compare: the row validator reports the reason
    labels = df[pert_col].astype(str)
    return sorted(set(labels[is_control]) & set(labels[~is_control]))


def validate_onboarding_data(adata) -> bool:
    """
    Validate data after onboarding stage.

    Args:
        adata: AnnData object with .obs DataFrame to validate

    Returns:
        True if validation passes, False otherwise
    """
    validator = ObsDataFrameValidator(GeneticOnboardingObsSchema)

    return _validate_obs(validator, adata.obs)


def validate_preprocessed_data(adata) -> bool:
    """
    Validate data after preprocessing/standardization.

    Args:
        adata: AnnData object with .obs DataFrame to validate

    Returns:
        True if validation passes, False otherwise
    """
    validator = ObsDataFrameValidator(GeneticPreprocessedObsSchema)

    return _validate_obs(validator, adata.obs)


def _validate_obs(validator: ObsDataFrameValidator, obs: pd.DataFrame) -> bool:
    """Row-level schema checks, plus the cross-row ones a schema cannot make."""
    is_valid = validator.validate_or_warn(obs)
    shared = check_control_labels_are_distinct(obs)
    if shared:
        logger.warning(
            f"The labels {shared} are carried by both control and perturbed "
            "rows, so the control column and the perturbation column disagree "
            "about which cells are controls. Give the control cells a label of "
            'their own ("ctrl", "non-targeting", "DMSO", ...).'
        )
        is_valid = False
    return is_valid


def validate_splits(train: list[str], test: list[str], val: list[str]) -> bool:
    """
    Validate train/test/val splits.

    Args:
        train: List of training conditions
        test: List of test conditions
        val: List of validation conditions

    Returns:
        True if validation passes, False otherwise
    """
    try:
        SplitConfigSchema(train=train, test=test, val=val)
        logger.success("Split validation passed")
        return True
    except ValidationError as e:
        logger.error(f"Split validation failed: {e}")
        return False
