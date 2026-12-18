"""
Unit tests for PertDataModule helper methods.

These tests directly call the extracted helper methods (_extract_data_by_condition,
_create_dataset) to verify they work correctly.
"""

import pytest
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
import torch

from gspp.data.datamodule import PertDataModule
from gspp.constants import CONDITION, CONDITION_NAME, CELL_TYPE, BATCH, DOSE


class TestExtractDataByCondition:
    """Unit tests for _extract_data_by_condition helper method."""

    @pytest.fixture
    def datamodule_with_data(self):
        """Create a PertDataModule instance with synthetic data for testing."""
        # Create synthetic treatment_data with sparse matrix
        n_cells = 100
        n_genes = 50
        X = sparse.csr_matrix(np.random.randn(n_cells, n_genes).astype(np.float32))
        adata = ad.AnnData(X)

        # Add observations
        conditions = ["GENE1+ctrl"] * 30 + ["GENE2+ctrl"] * 30 + ["GENE3+ctrl"] * 40
        adata.obs[CONDITION] = pd.Categorical(conditions)
        adata.obs[CONDITION_NAME] = [f"K562_{c}_1+1" for c in conditions]
        adata.obs[CELL_TYPE] = "K562"
        adata.obs[BATCH] = "batch1"
        adata.obs[DOSE] = "1+1"

        # Create a real datamodule instance and set minimal attributes
        dm = PertDataModule.__new__(PertDataModule)
        dm.treatment_data = adata
        dm.conditions = pd.Series([["GENE1"], ["GENE2"], ["GENE3"]] * 100)[:100]
        dm.conditions.index = adata.obs.index
        dm.condition_names = adata.obs[CONDITION_NAME]

        # Condition groups
        dm.condition_group = {
            "train": ["GENE1+ctrl", "GENE2+ctrl"],
            "val": ["GENE3+ctrl"],
            "test": [],
        }

        return dm

    def test_extract_train_split(self, datamodule_with_data):
        """Test _extract_data_by_condition extracts train split correctly."""
        cell_type_mask = np.ones(100, dtype=bool)

        # Call the actual helper method
        adata, conditions, condition_names = (
            datamodule_with_data._extract_data_by_condition("train", cell_type_mask)
        )

        # Assertions
        assert adata.shape[0] == 60, "Should extract 60 cells (30 GENE1 + 30 GENE2)"
        assert len(conditions) == 60
        assert len(condition_names) == 60

        # Check conditions are correct
        extracted_conds = set(adata.obs[CONDITION])
        assert extracted_conds == {"GENE1+ctrl", "GENE2+ctrl"}

    def test_extract_val_split(self, datamodule_with_data):
        """Test _extract_data_by_condition extracts validation split correctly."""
        cell_type_mask = np.ones(100, dtype=bool)

        # Call the actual helper method
        adata, conditions, condition_names = (
            datamodule_with_data._extract_data_by_condition("val", cell_type_mask)
        )

        assert adata.shape[0] == 40, "Should extract 40 cells (GENE3)"
        assert len(conditions) == 40
        assert len(condition_names) == 40
        assert set(adata.obs[CONDITION]) == {"GENE3+ctrl"}

    def test_empty_split_raises_error(self, datamodule_with_data):
        """Test that _extract_data_by_condition raises ValueError for empty splits."""
        cell_type_mask = np.ones(100, dtype=bool)

        # Test split has empty condition_group
        with pytest.raises(ValueError, match="Test split is empty"):
            datamodule_with_data._extract_data_by_condition(
                "test", cell_type_mask, validate_nonempty=True
            )

    def test_empty_split_allowed_when_validation_disabled(self, datamodule_with_data):
        """Test that validate_nonempty=False allows empty splits."""
        cell_type_mask = np.ones(100, dtype=bool)

        # Should not raise when validation is disabled
        adata, conditions, condition_names = (
            datamodule_with_data._extract_data_by_condition(
                "test", cell_type_mask, validate_nonempty=False
            )
        )

        assert adata.shape[0] == 0, "Should return empty adata"

    def test_cell_type_filtering(self, datamodule_with_data):
        """Test that cell type mask filters correctly."""
        # Create mask that excludes first 30 cells
        cell_type_mask = np.zeros(100, dtype=bool)
        cell_type_mask[30:] = True  # Only include cells 30-100

        adata, conditions, condition_names = (
            datamodule_with_data._extract_data_by_condition("train", cell_type_mask)
        )

        # GENE1+ctrl is cells 0-29 (excluded), GENE2+ctrl is cells 30-59 (included)
        assert adata.shape[0] == 30, "Should only extract GENE2+ctrl cells"
        assert set(adata.obs[CONDITION]) == {"GENE2+ctrl"}

    def test_no_overlap_between_splits(self, datamodule_with_data):
        """Test that train/val splits don't overlap."""
        cell_type_mask = np.ones(100, dtype=bool)

        train_adata, _, _ = datamodule_with_data._extract_data_by_condition(
            "train", cell_type_mask
        )
        val_adata, _, _ = datamodule_with_data._extract_data_by_condition(
            "val", cell_type_mask
        )

        # Check no overlap by comparing indices
        train_indices = set(train_adata.obs.index)
        val_indices = set(val_adata.obs.index)
        overlap = train_indices & val_indices
        assert len(overlap) == 0, "Train and val splits should not overlap"

        # Check they sum to total
        assert len(train_indices) + len(val_indices) == 100


class TestCreateDataset:
    """Unit tests for _create_dataset helper method."""

    @pytest.fixture
    def datamodule_with_dataset_params(self):
        """Create a PertDataModule instance configured for dataset creation."""
        n_cells = 50
        n_genes = 30

        # Create adata with sparse matrix
        X = sparse.csr_matrix(np.random.randn(n_cells, n_genes).astype(np.float32))
        adata = ad.AnnData(X)
        adata.obs[CONDITION] = ["GENE1+ctrl"] * 50
        adata.obs[CONDITION_NAME] = [f"K562_GENE1+ctrl_{i}" for i in range(50)]
        adata.obs[CELL_TYPE] = "K562"
        adata.obs[BATCH] = "batch1"
        adata.obs[DOSE] = "1+1"

        # Create control_data with sparse matrix
        control_X = sparse.csr_matrix(np.random.randn(20, n_genes).astype(np.float32))
        control_data = ad.AnnData(control_X)
        control_data.obs[CONDITION] = ["ctrl"] * 20
        control_data.obs[CONDITION_NAME] = [f"K562_ctrl_{i}" for i in range(20)]
        control_data.obs[CELL_TYPE] = "K562"
        control_data.obs[BATCH] = "batch1"
        control_data.obs[DOSE] = "0"

        # Create conditions and condition_names
        conditions = pd.Series([["GENE1"]] * 50)
        conditions.index = adata.obs.index
        condition_names = adata.obs[CONDITION_NAME]

        # Create a real datamodule instance and set required attributes
        dm = PertDataModule.__new__(PertDataModule)
        dm.device = "cpu"
        dm.match_cntr = "batch"
        dm.avg_cntr = False
        dm.obsm_key = "raw"

        return {
            "dm": dm,
            "adata": adata,
            "control_data": control_data,
            "conditions": conditions,
            "condition_names": condition_names,
        }

    def test_create_dataset_with_standard_params(self, datamodule_with_dataset_params):
        """Test _create_dataset creates dataset with standard parameters."""
        params = datamodule_with_dataset_params
        dm = params["dm"]

        # Call the actual helper method
        dataset = dm._create_dataset(
            params["adata"],
            params["control_data"],
            params["conditions"],
            params["condition_names"],
        )

        assert dataset is not None
        assert len(dataset) == 50, "Dataset should have 50 samples"

    def test_create_dataset_with_train_cond_names(self, datamodule_with_dataset_params):
        """Test _create_dataset handles train_cond_names parameter."""
        params = datamodule_with_dataset_params
        dm = params["dm"]

        train_cond_names = pd.Series(["ctrl_1", "ctrl_2"])

        # Call with train_cond_names (used only for training dataset)
        dataset = dm._create_dataset(
            params["adata"],
            params["control_data"],
            params["conditions"],
            params["condition_names"],
            train_cond_names=train_cond_names,
        )

        assert dataset is not None
        # When train_cond_names is provided, dataset includes both perturbation and control data
        # 50 perturbation cells + 20 control cells = 70 total
        assert len(dataset) == 70

    def test_create_dataset_uses_datamodule_attributes(
        self, datamodule_with_dataset_params
    ):
        """Test that _create_dataset pulls parameters from datamodule instance."""
        params = datamodule_with_dataset_params
        dm = params["dm"]

        # Modify datamodule attributes
        dm.match_cntr = "cell_type"
        dm.avg_cntr = True

        dataset = dm._create_dataset(
            params["adata"],
            params["control_data"],
            params["conditions"],
            params["condition_names"],
        )

        # The dataset should be created with these modified parameters
        assert dataset is not None
        assert len(dataset) == 50

class TestDatamoduleHelperIntegration:
    """
    Integration tests for helpers working together.

    These test that the extracted helpers compose correctly by calling
    the real methods on a PertDataModule instance.
    """

    def test_extract_then_create_workflow(self):
        """Test the full _extract_data_by_condition → _create_dataset workflow."""
        # Create treatment data with sparse matrix
        n_cells = 100
        n_genes = 50
        X = sparse.csr_matrix(np.random.randn(n_cells, n_genes).astype(np.float32))
        treatment_data = ad.AnnData(X)

        conditions_list = ["GENE1+ctrl"] * 60 + ["GENE2+ctrl"] * 40
        treatment_data.obs[CONDITION] = pd.Categorical(conditions_list)
        treatment_data.obs[CONDITION_NAME] = [f"K562_{c}_1+1" for c in conditions_list]
        treatment_data.obs[CELL_TYPE] = "K562"
        treatment_data.obs[BATCH] = "batch1"
        treatment_data.obs[DOSE] = "1+1"

        # Create control data with sparse matrix
        control_X = sparse.csr_matrix(np.random.randn(20, n_genes).astype(np.float32))
        control_data = ad.AnnData(control_X)
        control_data.obs[CELL_TYPE] = "K562"
        control_data.obs[BATCH] = "batch1"
        control_data.obs[DOSE] = "0"

        # Create datamodule instance and set required attributes
        dm = PertDataModule.__new__(PertDataModule)
        dm.treatment_data = treatment_data
        dm.conditions = pd.Series([["GENE1"]] * 60 + [["GENE2"]] * 40)
        dm.conditions.index = treatment_data.obs.index
        dm.condition_names = treatment_data.obs[CONDITION_NAME]
        dm.condition_group = {"train": ["GENE1+ctrl"]}
        dm.device = "cpu"
        dm.match_cntr = "batch"
        dm.avg_cntr = False
        dm.obsm_key = "raw"

        # Step 1: Extract using the real helper method
        cell_type_mask = np.ones(100, dtype=bool)
        adata, conditions, condition_names = dm._extract_data_by_condition(
            "train", cell_type_mask
        )

        assert adata.shape[0] == 60, "Should extract 60 cells (GENE1)"

        # Step 2: Create dataset using the real helper method
        dataset = dm._create_dataset(
            adata,
            control_data,
            conditions,
            condition_names,
        )

        # Verify end-to-end workflow
        assert dataset is not None
        assert len(dataset) == 60

    def test_multiple_splits_workflow(self):
        """Test extracting and creating multiple splits (train/val/test)."""
        # Create treatment data
        n_cells = 150
        n_genes = 50
        X = sparse.csr_matrix(np.random.randn(n_cells, n_genes).astype(np.float32))
        treatment_data = ad.AnnData(X)

        conditions_list = (
            ["GENE1+ctrl"] * 60 + ["GENE2+ctrl"] * 50 + ["GENE3+ctrl"] * 40
        )
        treatment_data.obs[CONDITION] = pd.Categorical(conditions_list)
        treatment_data.obs[CONDITION_NAME] = [f"K562_{c}_1+1" for c in conditions_list]
        treatment_data.obs[CELL_TYPE] = "K562"
        treatment_data.obs[BATCH] = "batch1"
        treatment_data.obs[DOSE] = "1+1"

        # Create control data
        control_X = sparse.csr_matrix(np.random.randn(30, n_genes).astype(np.float32))
        control_data = ad.AnnData(control_X)
        control_data.obs[CELL_TYPE] = "K562"
        control_data.obs[BATCH] = "batch1"
        control_data.obs[DOSE] = "0"

        # Create datamodule
        dm = PertDataModule.__new__(PertDataModule)
        dm.treatment_data = treatment_data
        dm.conditions = pd.Series(
            [["GENE1"]] * 60 + [["GENE2"]] * 50 + [["GENE3"]] * 40
        )
        dm.conditions.index = treatment_data.obs.index
        dm.condition_names = treatment_data.obs[CONDITION_NAME]
        dm.condition_group = {
            "train": ["GENE1+ctrl"],
            "val": ["GENE2+ctrl"],
            "test": ["GENE3+ctrl"],
        }
        dm.device = "cpu"
        dm.match_cntr = "batch"
        dm.avg_cntr = False
        dm.obsm_key = "raw"

        cell_type_mask = np.ones(150, dtype=bool)

        # Extract and create all three splits
        train_adata, train_cond, train_cond_names = dm._extract_data_by_condition(
            "train", cell_type_mask
        )
        train_dataset = dm._create_dataset(
            train_adata, control_data, train_cond, train_cond_names
        )

        val_adata, val_cond, val_cond_names = dm._extract_data_by_condition(
            "val", cell_type_mask
        )
        val_dataset = dm._create_dataset(
            val_adata, control_data, val_cond, val_cond_names
        )

        test_adata, test_cond, test_cond_names = dm._extract_data_by_condition(
            "test", cell_type_mask
        )
        test_dataset = dm._create_dataset(
            test_adata, control_data, test_cond, test_cond_names
        )

        # Verify all datasets created correctly
        assert len(train_dataset) == 60
        assert len(val_dataset) == 50
        assert len(test_dataset) == 40
        assert len(train_dataset) + len(val_dataset) + len(test_dataset) == 150
