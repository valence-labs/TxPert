"""
Unit tests for Pydantic validation schemas.

Tests the schema definitions for validating AnnData .obs DataFrames
at different pipeline stages.
"""

import pytest
from pydantic import ValidationError

from gspp.data.validation.schemas import (
    GeneticOnboardingObsSchema,
    GeneticPreprocessedObsSchema,
    SplitConfigSchema,
    SubgroupSchema,
)


class TestGeneticOnboardingObsSchema:
    """Tests for GeneticOnboardingObsSchema"""

    def test_valid_control_sample(self):
        """Test valid control sample."""
        data = {
            "gene_name": "non-targeting",
            "is_control": True,
            "cell_line": "K562",
            "batch_num": "1",
        }
        schema = GeneticOnboardingObsSchema(**data)
        assert schema.gene_name == "non-targeting"
        assert schema.is_control is True

    def test_valid_perturbed_sample(self):
        """Test valid perturbed sample."""
        data = {
            "gene_name": "BRCA1",
            "is_control": False,
            "cell_line": "K562",
            "batch_num": "1",
        }
        schema = GeneticOnboardingObsSchema(**data)
        assert schema.gene_name == "BRCA1"
        assert schema.is_control is False

    def test_invalid_empty_gene_name(self):
        """Test that empty gene_name raises error."""
        data = {
            "gene_name": "",
            "is_control": False,
            "cell_line": "K562",
            "batch_num": "1",
        }
        with pytest.raises(ValidationError, match="at least 1 character"):
            GeneticOnboardingObsSchema(**data)

    @pytest.mark.parametrize(
        "label", ["non-targeting", "control", "NTC", "DMSO", "ctrl"]
    )
    def test_control_may_keep_its_own_label(self, label):
        """is_control marks controls; their gene_name is the dataset's own."""
        data = {
            "gene_name": label,
            "is_control": True,
            "cell_line": "K562",
            "batch_num": "1",
        }
        assert GeneticOnboardingObsSchema(**data).gene_name == label

    @pytest.mark.parametrize("label", ["non-targeting", "ctrl"])
    def test_non_control_with_a_control_label_rejected(self, label):
        """is_control and gene_name must not contradict each other."""
        data = {
            "gene_name": label,
            "is_control": False,
            "cell_line": "K562",
            "batch_num": "1",
        }
        with pytest.raises(ValidationError, match="disagree"):
            GeneticOnboardingObsSchema(**data)

    def test_empty_cell_line_rejected(self):
        """Test that empty cell_line is rejected."""
        data = {
            "gene_name": "non-targeting",
            "is_control": True,
            "cell_line": "",
            "batch_num": "1",
        }
        with pytest.raises(ValidationError):
            GeneticOnboardingObsSchema(**data)


class TestGeneticPreprocessedObsSchema:
    """Tests for GeneticPreprocessedObsSchema"""

    def test_valid_preprocessed_control(self):
        """Test valid preprocessed control sample."""
        data = {
            "gene_name": "non-targeting",
            "is_control": True,
            "cell_line": "K562",
            "batch_num": "1",
            "condition": "ctrl",
            "dose": "1",
            "control": 1,
            "batch": "batch_1",
            "condition_name": "K562_ctrl_1",
        }
        schema = GeneticPreprocessedObsSchema(**data)
        assert schema.condition == "ctrl"
        assert schema.dose == "1"
        assert schema.control == 1

    def test_valid_preprocessed_perturbation(self):
        """Test valid preprocessed perturbation sample."""
        data = {
            "gene_name": "BRCA1",
            "is_control": False,
            "cell_line": "K562",
            "batch_num": "1",
            "condition": "BRCA1+ctrl",
            "dose": "1+1",
            "control": 0,
            "batch": "batch_1",
            "condition_name": "K562_BRCA1+ctrl_1+1",
        }
        schema = GeneticPreprocessedObsSchema(**data)
        assert schema.condition == "BRCA1+ctrl"
        assert schema.dose == "1+1"
        assert schema.control == 0

    def test_control_must_have_ctrl_condition(self):
        """Test that control samples must have condition='ctrl'."""
        data = {
            "gene_name": "non-targeting",
            "is_control": True,
            "cell_line": "K562",
            "batch_num": "1",
            "condition": "BRCA1+ctrl",  # Wrong!
            "dose": "1",
            "control": 1,
            "batch": "batch_1",
            "condition_name": "K562_ctrl_1",
        }
        with pytest.raises(ValidationError, match="condition='ctrl'"):
            GeneticPreprocessedObsSchema(**data)

    def test_perturbation_must_end_with_ctrl(self):
        """Test that non-control condition must end with '+ctrl'."""
        data = {
            "gene_name": "BRCA1",
            "is_control": False,
            "cell_line": "K562",
            "batch_num": "1",
            "condition": "BRCA1",  # Missing +ctrl!
            "dose": "1+1",
            "control": 0,
            "batch": "batch_1",
            "condition_name": "K562_BRCA1_1+1",
        }
        with pytest.raises(ValidationError, match="must be written 'GENE\\+ctrl'"):
            GeneticPreprocessedObsSchema(**data)

    def test_invalid_dose_format(self):
        """Test that dose must be '+' separated integers."""
        data = {
            "gene_name": "BRCA1",
            "is_control": False,
            "cell_line": "K562",
            "batch_num": "1",
            "condition": "BRCA1+ctrl",
            "dose": "1.5+2.3",  # Not integers!
            "control": 0,
            "batch": "batch_1",
            "condition_name": "K562_BRCA1+ctrl_1+1",
        }
        with pytest.raises(ValidationError, match="separated integers"):
            GeneticPreprocessedObsSchema(**data)

    def test_control_field_must_match_the_condition(self):
        """control=0 with condition='ctrl' is the same contradiction as before.

        It used to be caught by comparing control with is_control. A
        preprocessed frame no longer has is_control -- standardization consumes
        it -- so the condition validator catches it instead.
        """
        data = {
            "gene_name": "non-targeting",
            "cell_line": "K562",
            "condition": "ctrl",
            "dose": "1",
            "control": 0,  # Inconsistent!
            "batch": "batch_1",
            "condition_name": "K562_ctrl_1",
        }
        with pytest.raises(ValidationError, match="must name a perturbation target"):
            GeneticPreprocessedObsSchema(**data)

    def test_preprocessed_rows_do_not_need_the_onboarding_columns(self):
        """standardization consumes is_control and batch_num; control/batch replace them.

        Requiring them of a preprocessed frame made the schema reject every
        real one, which is why nothing had noticed it was wrong.
        """
        GeneticPreprocessedObsSchema(
            gene_name="BRCA1",
            cell_line="K562",
            condition="BRCA1+ctrl",
            dose="1+1",
            control=0,
            batch=1,  # an int, as standardization leaves it
            condition_name="K562_BRCA1+ctrl_1+1",
        )


class TestSplitConfigSchema:
    """Tests for SplitConfigSchema"""

    def test_valid_splits(self):
        """Test valid non-overlapping splits."""
        splits = SplitConfigSchema(
            train=["GENE1+ctrl", "GENE2+ctrl"], test=["GENE3+ctrl"], val=["GENE4+ctrl"]
        )
        assert len(splits.train) == 2
        assert len(splits.test) == 1
        assert len(splits.val) == 1

    def test_train_test_overlap_rejected(self):
        """Test that train/test overlap is rejected."""
        with pytest.raises(ValidationError, match="Train/test overlap"):
            SplitConfigSchema(
                train=["GENE1+ctrl", "GENE2+ctrl"],
                test=["GENE2+ctrl"],  # Overlap!
                val=["GENE3+ctrl"],
            )

    def test_train_val_overlap_rejected(self):
        """Test that train/val overlap is rejected."""
        with pytest.raises(ValidationError, match="Train/val overlap"):
            SplitConfigSchema(
                train=["GENE1+ctrl", "GENE2+ctrl"],
                test=["GENE3+ctrl"],
                val=["GENE1+ctrl"],  # Overlap!
            )

    def test_test_val_overlap_rejected(self):
        """Test that test/val overlap is rejected."""
        with pytest.raises(ValidationError, match="Test/val overlap"):
            SplitConfigSchema(
                train=["GENE1+ctrl", "GENE2+ctrl"],
                test=["GENE3+ctrl"],
                val=["GENE3+ctrl"],  # Overlap!
            )

    def test_duplicate_within_split_rejected(self):
        """Test that duplicates within a split are rejected."""
        with pytest.raises(ValidationError, match="Duplicate"):
            SplitConfigSchema(
                train=["GENE1+ctrl", "GENE1+ctrl"],  # Duplicate!
                test=["GENE2+ctrl"],
                val=["GENE3+ctrl"],
            )

    def test_empty_split_rejected(self):
        """Test that empty splits are rejected."""
        with pytest.raises(ValidationError):
            SplitConfigSchema(
                train=[], test=["GENE1+ctrl"], val=["GENE2+ctrl"]  # Empty!
            )


class TestSubgroupSchema:
    """Tests for SubgroupSchema"""

    def test_valid_subgroup(self):
        """Test valid subgroup schema."""
        subgroup = SubgroupSchema(
            test_subgroup={
                "combo_seen0": [],
                "combo_seen1": ["GENE1+GENE2+ctrl"],
                "combo_seen2": [],
                "unseen_single": ["GENE3+ctrl"],
            },
            val_subgroup={
                "combo_seen0": [],
                "combo_seen1": [],
                "combo_seen2": [],
                "unseen_single": ["GENE4+ctrl"],
            },
        )
        assert len(subgroup.test_subgroup.unseen_single) == 1
        assert len(subgroup.val_subgroup.unseen_single) == 1

    def test_empty_subgroups(self):
        """Test that all empty subgroups is valid."""
        subgroup = SubgroupSchema(
            test_subgroup={
                "combo_seen0": [],
                "combo_seen1": [],
                "combo_seen2": [],
                "unseen_single": [],
            },
            val_subgroup={
                "combo_seen0": [],
                "combo_seen1": [],
                "combo_seen2": [],
                "unseen_single": [],
            },
        )
        assert len(subgroup.test_subgroup.combo_seen0) == 0


def _preprocessed_row(condition: str, is_control: bool = False):
    return {
        "gene_name": "non-targeting" if is_control else condition.split("+")[0],
        "is_control": is_control,
        "cell_line": "K562",
        "batch_num": "1",
        "condition": condition,
        "dose": "1+1",
        "control": 1 if is_control else 0,
        "batch": "batch_1",
        "condition_name": f"K562_{condition}_1+1",
    }


@pytest.mark.parametrize("condition", ["BRCA1+ctrl", "A+B", "MAPK1+DUSP9"])
def test_preprocessed_accepts_singles_and_combinations(condition):
    """A combination names its targets and carries no '+ctrl'."""
    assert (
        GeneticPreprocessedObsSchema(**_preprocessed_row(condition)).condition
        == condition
    )


@pytest.mark.parametrize("condition", ["BRCA1", "ctrl"])
def test_preprocessed_rejects_bad_non_control_conditions(condition):
    with pytest.raises(Exception):
        GeneticPreprocessedObsSchema(**_preprocessed_row(condition))
