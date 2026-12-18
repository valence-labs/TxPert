"""
Data validation package for GSP.

Provides Pydantic schemas and validators for AnnData objects at different
pipeline stages (onboarding, preprocessing, caching).
"""

from .schemas import (
    BaseObsSchema,
    GeneticOnboardingObsSchema,
    GeneticPreprocessedObsSchema,
    SplitConfigSchema,
    SubgroupSchema,
)

from .validators import (
    ObsDataFrameValidator,
    validate_onboarding_data,
    validate_preprocessed_data,
    validate_splits,
)

__all__ = [
    # Schemas
    "BaseObsSchema",
    "GeneticOnboardingObsSchema",
    "GeneticPreprocessedObsSchema",
    "SplitConfigSchema",
    "SubgroupSchema",
    # Validators
    "ObsDataFrameValidator",
    "validate_onboarding_data",
    "validate_preprocessed_data",
    "validate_splits",
]
