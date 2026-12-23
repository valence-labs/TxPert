"""
Unit tests for PerturbationHandler classes.

Tests the handler interface for genetic perturbations,
ensuring they correctly handle type-specific logic without if/else branching.
"""

import pytest
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse

from gspp.data.pert_handler import (
    PerturbationHandler,
    GeneticPertHandler,
)
from gspp.constants import GENE_NAME, IS_CONTROL, CONDITION


class TestGeneticPertHandler:
    """Tests for GeneticPertHandler"""

    @pytest.fixture
    def genetic_handler(self):
        return GeneticPertHandler()

    @pytest.fixture
    def genetic_adata(self):
        """Create synthetic genetic perturbation AnnData"""
        n_cells = 100
        n_genes = 50
        X = sparse.csr_matrix(np.random.randn(n_cells, n_genes).astype(np.float32))

        # Create gene names for var
        gene_names_var = [f"GENE{i}" for i in range(n_genes)]

        # Create adata with proper var_names
        adata = ad.AnnData(X)
        adata.var[GENE_NAME] = gene_names_var
        adata.var_names = gene_names_var  # Set var_names for indexing

        # Add observations: 50 control, 50 perturbed
        gene_names = ["non-targeting"] * 50 + ["GENE1"] * 50
        adata.obs[GENE_NAME] = pd.Categorical(gene_names)
        adata.obs[IS_CONTROL] = [True] * 50 + [False] * 50

        # Add condition column (needed for dose processing)
        adata.obs[CONDITION] = pd.Categorical(["ctrl"] * 50 + ["GENE1+ctrl"] * 50)

        # Set expression for GENE1: knockdown in perturbed cells
        gene1_idx = gene_names_var.index("GENE1")  # Get correct index
        adata.X[:50, gene1_idx] = 1.0  # Control expression
        adata.X[50:, gene1_idx] = 0.2  # Knocked down expression

        return adata

    def test_pert_column_name(self, genetic_handler):
        """Test that genetic handler returns correct column name"""
        assert genetic_handler.pert_column_name == GENE_NAME

    def test_process_dose_info_sets_from_condition(
        self, genetic_handler, genetic_adata
    ):
        """Test that dose is derived from condition format (matching real pipeline)"""
        # Set conditions in the format used by real data
        # Controls have "ctrl", perturbations have "GENE1+ctrl"
        genetic_adata.obs[CONDITION] = ["ctrl"] * 50 + ["GENE1+ctrl"] * 50

        result = genetic_handler.process_dose_info(genetic_adata)

        assert "dose" in result.obs.columns
        # Controls (1 part) should have dose "1"
        assert all(result.obs.iloc[:50]["dose"] == "1")
        # Perturbations (2 parts) should have dose "1+1"
        assert all(result.obs.iloc[50:]["dose"] == "1+1")

    def test_process_dose_info_keeps_existing(self, genetic_handler, genetic_adata):
        """Test that existing dose column is preserved"""
        genetic_adata.obs[CONDITION] = ["GENE1+ctrl"] * 100
        genetic_adata.obs["dose"] = "2+2"
        result = genetic_handler.process_dose_info(genetic_adata)

        # Should preserve existing dose
        assert all(result.obs["dose"] == "2+2")


class TestHandlerInterface:
    """Tests for the PerturbationHandler interface"""

    def test_genetic_implements_interface(self):
        """Test that GeneticPertHandler implements all abstract methods"""
        handler = GeneticPertHandler()

        # Check all required methods/properties exist
        assert hasattr(handler, "pert_column_name")
        assert isinstance(handler.pert_column_name, str)
        assert callable(getattr(handler, "process_dose_info"))

    def test_cannot_instantiate_base_class(self):
        """Test that abstract base class cannot be instantiated"""
        with pytest.raises(TypeError):
            PerturbationHandler()
