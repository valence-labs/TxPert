"""
Validator utilities for AnnData .obs DataFrames.

Provides wrapper classes and helper functions to validate DataFrames
against Pydantic schemas.
"""

from typing import Type
import pandas as pd
from pydantic import ValidationError
from loguru import logger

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


def validate_onboarding_data(adata) -> bool:
    """
    Validate data after onboarding stage.

    Args:
        adata: AnnData object with .obs DataFrame to validate

    Returns:
        True if validation passes, False otherwise
    """
    validator = ObsDataFrameValidator(GeneticOnboardingObsSchema)

    return validator.validate_or_warn(adata.obs)


def validate_preprocessed_data(adata) -> bool:
    """
    Validate data after preprocessing/standardization.

    Args:
        adata: AnnData object with .obs DataFrame to validate

    Returns:
        True if validation passes, False otherwise
    """
    validator = ObsDataFrameValidator(GeneticPreprocessedObsSchema)

    return validator.validate_or_warn(adata.obs)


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
