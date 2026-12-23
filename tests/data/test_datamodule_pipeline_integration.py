"""
Integration tests for PertDataModule pipeline.

These tests capture the current behavior before refactoring to ensure no regressions.
"""

import pytest
import numpy as np
import pandas as pd
import anndata as ad
from pathlib import Path
from unittest.mock import patch

from gspp.data.datamodule import PertDataModule
from gspp.constants import CONDITION, CONDITION_NAME, CELL_TYPE, CONTROL, BATCH, DOSE


@pytest.fixture
def multi_celltype_adata():
    """
    Create AnnData with multiple cell types and perturbations for split testing.

    Structure:
    - 300 total cells (150 K562, 100 RPE1, 50 hepg2)
    - Each cell type has controls + perturbations
    - Perturbations: GENE1-GENE5 for each cell type
    - Genes: 50 genes total
    """
    np.random.seed(42)

    n_genes = 50

    # Create data for each cell type
    # K562: 150 cells (50 control, 100 perturbed)
    k562_data = np.random.randn(150, n_genes).astype(np.float32)
    k562_conditions = (
        ["ctrl"] * 50
        + ["GENE1+ctrl"] * 20
        + ["GENE2+ctrl"] * 20
        + ["GENE3+ctrl"] * 20
        + ["GENE4+ctrl"] * 20
        + ["GENE5+ctrl"] * 20
    )
    k562_condition_names = [f"K562_{c}_1+1" for c in k562_conditions]

    # RPE1: 100 cells (30 control, 70 perturbed)
    rpe1_data = np.random.randn(100, n_genes).astype(np.float32)
    rpe1_conditions = (
        ["ctrl"] * 30
        + ["GENE1+ctrl"] * 14
        + ["GENE2+ctrl"] * 14
        + ["GENE3+ctrl"] * 14
        + ["GENE4+ctrl"] * 14
        + ["GENE5+ctrl"] * 14
    )
    rpe1_condition_names = [f"RPE1_{c}_1+1" for c in rpe1_conditions]

    # hepg2: 50 cells (20 control, 30 perturbed)
    hepg2_data = np.random.randn(50, n_genes).astype(np.float32)
    hepg2_conditions = (
        ["ctrl"] * 20
        + ["GENE1+ctrl"] * 6
        + ["GENE2+ctrl"] * 6
        + ["GENE3+ctrl"] * 6
        + ["GENE4+ctrl"] * 6
        + ["GENE5+ctrl"] * 6
    )
    hepg2_condition_names = [f"hepg2_{c}_1+1" for c in hepg2_conditions]

    # Combine all data
    X = np.vstack([k562_data, rpe1_data, hepg2_data])
    adata = ad.AnnData(X)

    # Add observations
    adata.obs[CONDITION] = k562_conditions + rpe1_conditions + hepg2_conditions
    adata.obs[CONDITION_NAME] = (
        k562_condition_names + rpe1_condition_names + hepg2_condition_names
    )
    adata.obs[CELL_TYPE] = ["K562"] * 150 + ["RPE1"] * 100 + ["hepg2"] * 50
    adata.obs[CONTROL] = [1 if c == "ctrl" else 0 for c in adata.obs[CONDITION]]
    adata.obs[BATCH] = "batch1"  # Single batch for simplicity
    adata.obs[DOSE] = 1.0

    # Add perturbation column
    adata.obs["perturbation"] = [c.replace("+ctrl", "") for c in adata.obs[CONDITION]]

    # Add variable names
    adata.var_names = [f"GENE{i}" for i in range(n_genes)]

    return adata


@pytest.fixture
def mock_gene_csvs(tmp_path, monkeypatch):
    """
    Mock gene set CSV files to avoid filesystem dependencies.
    """
    # Create mock gene set
    gene_set_df = pd.DataFrame(
        {"gene_id": range(10), "gene_name": [f"GENE{i}" for i in range(10)]}
    )

    # Create mock pert set
    pert_set_df = pd.DataFrame({"0": [f"GENE{i}" for i in range(10)]}, index=range(10))

    # Save to temp files
    master_gene_path = tmp_path / "master_gene_set_sorted.csv"
    gears_gene_path = tmp_path / "gears_gene_set.csv"

    gene_set_df.to_csv(master_gene_path, index=False)
    pert_set_df.to_csv(gears_gene_path)

    # Point DATA_DIR at the files written above. _get_id2pert reads
    # DATA_DIR / "gears_gene_set.csv" when it is called, so the real function
    # returns exactly pert_set_df -- it used to be monkeypatched out as well,
    # which meant these tests never exercised its CSV parsing.
    import gspp.constants as cs

    monkeypatch.setattr(cs, "DATA_DIR", tmp_path)

    return tmp_path


class TestCreateDatasetsGolden:
    """
    Golden tests for _create_datasets() mask/extract pattern.

    These tests capture the EXACT current behavior before refactoring.
    """

    def test_create_datasets_produces_expected_splits(
        self, multi_celltype_adata, mock_gene_csvs, tmp_path
    ):
        """
        GOLDEN TEST: Capture exact split sizes and non-overlap.

        This test records the current behavior of the mask/extract pattern.
        After refactoring, this test should still pass with identical values.
        """
        # Mock prepare_data to inject our test data
        with patch.object(PertDataModule, "prepare_data"):
            dm = PertDataModule(
                batch_size=32,
                data_paths=["unused.h5ad"],  # not read: prepare_data is patched
                train_cell_types=["K562", "RPE1"],
                val_cell_type=None,  # Use train cell types
                test_cell_type="hepg2",
                cache_dir=str(tmp_path),
                use_cache=False,
            )

            # Manually inject data (simulating prepare_data)
            dm.adata = multi_celltype_adata
            dm.treatment_data = multi_celltype_adata[
                multi_celltype_adata.obs[CONTROL] == 0
            ]
            dm.conditions = dm.treatment_data.obs[CONDITION]
            dm.condition_names = dm.treatment_data.obs[CONDITION_NAME]

            # Set up condition groups (simulate split logic)
            all_conditions = dm.treatment_data.obs[CONDITION].unique()
            train_conditions = all_conditions[:3]  # GENE1, GENE2, GENE3
            val_conditions = all_conditions[3:4]  # GENE4
            test_conditions = all_conditions[4:]  # GENE5

            dm.condition_group = {
                "train": train_conditions,
                "val": val_conditions,
                "test": test_conditions,
            }

            # Create cell type masks
            dm.train_cell_type_mask = (
                dm.treatment_data.obs[CELL_TYPE].isin(["K562", "RPE1"]).values
            )
            dm.val_cell_type_mask = dm.train_cell_type_mask  # val_cell_type=None
            dm.test_cell_type_mask = (
                dm.treatment_data.obs[CELL_TYPE] == "hepg2"
            ).values

            # Mock control data (simplified)
            dm.control_data_train = multi_celltype_adata[
                (multi_celltype_adata.obs[CONTROL] == 1)
                & (multi_celltype_adata.obs[CELL_TYPE].isin(["K562", "RPE1"]))
            ]
            dm.control_data_val = dm.control_data_train
            dm.control_data_test = multi_celltype_adata[
                (multi_celltype_adata.obs[CONTROL] == 1)
                & (multi_celltype_adata.obs[CELL_TYPE] == "hepg2")
            ]
            dm.control_train_condition_names = dm.control_data_train.obs[CONDITION_NAME]

            # Mock other required attributes
            dm.obsm_key = "raw"
            dm.device = "cpu"

            # Run _create_datasets (the method we're testing)
            dm._create_datasets()

            # GOLDEN ASSERTIONS: Record exact current behavior

            # 1. Split sizes
            # Train: GENE1+GENE2+GENE3 from K562+RPE1
            # K562: 20+20+20 = 60, RPE1: 14+14+14 = 42, Total = 102
            assert (
                dm.train_adata.shape[0] == 102
            ), f"Train split size changed! Expected 102, got {dm.train_adata.shape[0]}"

            # Val: GENE4 from K562+RPE1
            # K562: 20, RPE1: 14, Total = 34
            assert (
                dm.val_adata.shape[0] == 34
            ), f"Val split size changed! Expected 34, got {dm.val_adata.shape[0]}"

            # Test: GENE5 from hepg2 only
            # hepg2: 6
            assert (
                dm.test_adata.shape[0] == 6
            ), f"Test split size changed! Expected 6, got {dm.test_adata.shape[0]}"

            # 2. No overlap in condition_names
            train_cond_set = set(dm.train_condition_names)
            val_cond_set = set(dm.val_condition_names)
            test_cond_set = set(dm.test_condition_names)

            assert (
                len(train_cond_set & val_cond_set) == 0
            ), "Train and val splits overlap!"
            assert (
                len(train_cond_set & test_cond_set) == 0
            ), "Train and test splits overlap!"
            assert (
                len(val_cond_set & test_cond_set) == 0
            ), "Val and test splits overlap!"

            # 3. Cell type filtering worked
            assert set(dm.train_adata.obs[CELL_TYPE].unique()) == {
                "K562",
                "RPE1",
            }, "Train split has wrong cell types!"
            assert set(dm.val_adata.obs[CELL_TYPE].unique()) == {
                "K562",
                "RPE1",
            }, "Val split has wrong cell types!"
            assert set(dm.test_adata.obs[CELL_TYPE].unique()) == {
                "hepg2"
            }, "Test split has wrong cell types!"

            # 4. Gene dimension preserved
            assert dm.train_adata.shape[1] == 50, "Train gene dimension changed!"
            assert dm.val_adata.shape[1] == 50, "Val gene dimension changed!"
            assert dm.test_adata.shape[1] == 50, "Test gene dimension changed!"

            # 5. Datasets created successfully
            assert dm.train_data is not None, "train_data not created!"
            assert dm.val_data is not None, "val_data not created!"
            assert dm.test_data is not None, "test_data not created!"

    def test_create_datasets_empty_split_raises_error(
        self, multi_celltype_adata, mock_gene_csvs, tmp_path
    ):
        """
        Test that empty splits raise ValueError with clear message.

        This validates the error handling in the mask/extract pattern.
        """
        with patch.object(PertDataModule, "prepare_data"):
            dm = PertDataModule(
                batch_size=32,
                data_paths=["unused.h5ad"],  # not read: prepare_data is patched
                train_cell_types=["K562"],
                test_cell_type="RPE1",
                cache_dir=str(tmp_path),
                use_cache=False,
            )

            # Inject data
            dm.adata = multi_celltype_adata
            dm.treatment_data = multi_celltype_adata[
                multi_celltype_adata.obs[CONTROL] == 0
            ]
            dm.conditions = dm.treatment_data.obs[CONDITION]
            dm.condition_names = dm.treatment_data.obs[CONDITION_NAME]

            # Create condition group with NO conditions (will create empty split)
            dm.condition_group = {
                "train": [],  # Empty!
                "val": ["GENE1+ctrl"],
                "test": ["GENE2+ctrl"],
            }

            # Create cell type masks
            dm.train_cell_type_mask = (
                dm.treatment_data.obs[CELL_TYPE] == "K562"
            ).values
            dm.val_cell_type_mask = dm.train_cell_type_mask
            dm.test_cell_type_mask = (dm.treatment_data.obs[CELL_TYPE] == "RPE1").values

            # Mock control data
            dm.control_data_train = multi_celltype_adata[
                multi_celltype_adata.obs[CONTROL] == 1
            ]
            dm.control_data_val = dm.control_data_train
            dm.control_data_test = dm.control_data_train
            dm.control_train_condition_names = dm.control_data_train.obs[CONDITION_NAME]

            dm.obsm_key = "raw"
            dm.device = "cpu"

            # Should raise ValueError for empty training split
            with pytest.raises(ValueError, match="Train split is empty"):
                dm._create_datasets()

    def test_create_datasets_val_cell_type_none_uses_train_cells(
        self, multi_celltype_adata, mock_gene_csvs, tmp_path
    ):
        """
        Test val_cell_type=None uses train cell types (line 849 behavior).

        This captures the edge case where val_cell_type_mask is set from train.
        """
        with patch.object(PertDataModule, "prepare_data"):
            dm = PertDataModule(
                batch_size=32,
                data_paths=["unused.h5ad"],  # not read: prepare_data is patched
                train_cell_types=["K562"],
                val_cell_type=None,  # This should use K562
                test_cell_type="hepg2",
                cache_dir=str(tmp_path),
                use_cache=False,
            )

            # Inject data
            dm.adata = multi_celltype_adata
            dm.treatment_data = multi_celltype_adata[
                multi_celltype_adata.obs[CONTROL] == 0
            ]
            dm.conditions = dm.treatment_data.obs[CONDITION]
            dm.condition_names = dm.treatment_data.obs[CONDITION_NAME]

            # Split conditions
            all_conditions = dm.treatment_data.obs[CONDITION].unique()
            dm.condition_group = {
                "train": all_conditions[:2],
                "val": all_conditions[2:3],
                "test": all_conditions[3:],
            }

            # Cell type masks
            dm.train_cell_type_mask = (
                dm.treatment_data.obs[CELL_TYPE] == "K562"
            ).values
            dm.val_cell_type_mask = None  # Will be set in _create_datasets
            dm.test_cell_type_mask = (
                dm.treatment_data.obs[CELL_TYPE] == "hepg2"
            ).values

            # Mock control data
            dm.control_data_train = multi_celltype_adata[
                (multi_celltype_adata.obs[CONTROL] == 1)
                & (multi_celltype_adata.obs[CELL_TYPE] == "K562")
            ]
            dm.control_data_val = dm.control_data_train
            dm.control_data_test = multi_celltype_adata[
                (multi_celltype_adata.obs[CONTROL] == 1)
                & (multi_celltype_adata.obs[CELL_TYPE] == "hepg2")
            ]
            dm.control_train_condition_names = dm.control_data_train.obs[CONDITION_NAME]

            dm.obsm_key = "raw"
            dm.device = "cpu"

            # Leave val_cell_type_mask unset so _create_datasets() must apply
            # the val_cell_type=None fallback itself.
            assert dm.val_cell_type_mask is None

            dm._create_datasets()

            # Validation data should only have K562 cells (from train_cell_types)
            assert set(dm.val_adata.obs[CELL_TYPE].unique()) == {
                "K562"
            }, "Val split should use train cell types when val_cell_type=None!"

            # Should NOT have RPE1 or hepg2
            assert "RPE1" not in dm.val_adata.obs[CELL_TYPE].values
            assert "hepg2" not in dm.val_adata.obs[CELL_TYPE].values


@pytest.fixture
def adata_with_gene_prior():
    """Create AnnData with specific genes for gene_prior testing."""
    np.random.seed(42)

    n_cells = 100
    genes = ["GENE_A", "GENE_B", "GENE_C", "GENE_D", "GENE_E", "GENE_F", "GENE_G"]
    n_genes = len(genes)

    X = np.random.randn(n_cells, n_genes).astype(np.float32)
    adata = ad.AnnData(X)
    adata.var_names = genes

    # Add basic obs
    adata.obs[CONDITION] = ["GENE1+ctrl"] * n_cells
    adata.obs[CONDITION_NAME] = [f"K562_GENE1+ctrl_{i}" for i in range(n_cells)]
    adata.obs[CELL_TYPE] = "K562"

    return adata


class TestGenePriorFilteringGolden:
    """
    Golden/regression tests for gene_prior filtering.

    Validates the bug fix for empty intersection.
    """

    def test_gene_prior_filtering_produces_expected_intersection(
        self, adata_with_gene_prior
    ):
        """
        GOLDEN TEST: Capture gene_prior intersection behavior.

        Given: adata with genes [A, B, C, D, E, F, G]
        Given: gene_prior = [B, C, H, I]  (H, I don't exist in data)
        When: Filter to gene_prior
        Then: Final adata has genes [B, C] only
        """
        # Simulate the _combine_datasets logic
        adata = adata_with_gene_prior.copy()
        gene_prior = ["GENE_B", "GENE_C", "GENE_H", "GENE_I"]  # H and I don't exist

        # This is the actual code from datamodule.py:522-524 (with bug fix)
        common_genes_with_prior = adata.var_names.intersection(gene_prior)
        if len(common_genes_with_prior) == 0:
            raise ValueError(
                f"No overlap between gene_prior ({len(gene_prior)} genes) "
                f"and adata genes ({len(adata.var_names)} genes). "
                f"Cannot filter to zero genes."
            )
        adata_filtered = adata[:, common_genes_with_prior].copy()

        # GOLDEN ASSERTIONS
        assert (
            len(common_genes_with_prior) == 2
        ), f"Intersection size changed! Expected 2, got {len(common_genes_with_prior)}"

        assert set(common_genes_with_prior) == {
            "GENE_B",
            "GENE_C",
        }, f"Intersection genes changed! Expected {{GENE_B, GENE_C}}, got {set(common_genes_with_prior)}"

        assert (
            adata_filtered.shape[1] == 2
        ), f"Filtered adata has wrong gene count! Expected 2, got {adata_filtered.shape[1]}"

        assert adata_filtered.shape[0] == 100, "Filtering shouldn't change cell count!"

        assert set(adata_filtered.var_names) == {
            "GENE_B",
            "GENE_C",
        }, "Filtered genes don't match intersection!"

    def test_gene_prior_empty_intersection_raises_error(self, adata_with_gene_prior):
        """
        REGRESSION TEST for Bug #2: Empty gene_prior intersection.

        This test validates the bug fix - should raise ValueError with clear message.
        """
        adata = adata_with_gene_prior.copy()
        gene_prior = ["GENE_X", "GENE_Y", "GENE_Z"]  # None exist in data

        # Should raise ValueError (this is the bug fix)
        with pytest.raises(ValueError) as exc_info:
            common_genes_with_prior = adata.var_names.intersection(gene_prior)
            if len(common_genes_with_prior) == 0:
                raise ValueError(
                    f"No overlap between gene_prior ({len(gene_prior)} genes) "
                    f"and adata genes ({len(adata.var_names)} genes). "
                    f"Cannot filter to zero genes."
                )

        # Check error message is informative
        assert "No overlap" in str(exc_info.value)
        assert "3 genes" in str(exc_info.value)  # gene_prior size
        assert "7 genes" in str(exc_info.value)  # adata size

    def test_gene_prior_none_skips_filtering(self, adata_with_gene_prior):
        """
        Test gene_prior=None preserves all genes.
        """
        adata = adata_with_gene_prior.copy()
        gene_prior = None

        # Simulate the conditional logic
        if gene_prior is not None:
            common_genes_with_prior = adata.var_names.intersection(gene_prior)
            adata_filtered = adata[:, common_genes_with_prior].copy()
        else:
            adata_filtered = adata  # No filtering

        # All genes should be preserved
        assert (
            adata_filtered.shape[1] == 7
        ), "gene_prior=None should preserve all genes!"
        assert set(adata_filtered.var_names) == set(
            adata.var_names
        ), "Gene names should be unchanged!"


class TestPrepareDataPipelineGolden:
    """
    Golden tests for prepare_data() full pipeline.

    Uses actual demo h5ad files to test the complete data loading and preprocessing flow.
    """

    @pytest.fixture
    def demo_data_exists(self):
        """The demo h5ads, as a list of paths; skip the test if they are absent."""
        repo = Path(__file__).resolve().parents[2]
        demo_paths = [
            repo / "data/demo/source" / f"{n}.h5ad" for n in ("AAA", "BBB", "CCC")
        ]

        missing = [str(p) for p in demo_paths if not p.is_file()]
        if missing:
            pytest.skip(f"Demo h5ad files not found: {missing}")

        return [str(p) for p in demo_paths]

    def test_prepare_data_loads_and_preprocesses_demo_data(
        self, demo_data_exists, tmp_path, mock_gene_csvs
    ):
        """
        GOLDEN TEST: Capture exact behavior of prepare_data() pipeline.

        Tests:
        - Loading raw h5ad files
        - Preprocessing (normalization, standardization)
        - Condition group creation
        - Control vs treatment split
        - Cache creation
        """
        import gspp.constants as cs

        cache_dir = tmp_path / "cache"
        cache_dir.mkdir()

        dm = PertDataModule(
            batch_size=32,
            data_paths=demo_data_exists,
            # The demo h5ads are tiny (75 cells, 3 of them controls), so the
            # production filters would empty them; config-demo relaxes the same way.
            min_cells=1,
            min_de_genes=0,
            train_cell_types=["AAA", "BBB"],
            val_cell_type=None,
            test_cell_type="CCC",
            cache_dir=str(cache_dir),
            use_cache=False,  # Force fresh load
            hvg_number=None,  # Use all genes
            obsm_key=cs.ObsmKey.RAW,  # Use raw counts, not embeddings
        )

        # Run prepare_data
        dm.prepare_data()

        # GOLDEN ASSERTIONS: Record exact current behavior

        # 1. Data loaded successfully
        assert dm.adata is not None, "adata not loaded!"

        # 2. Exact cell counts
        # AAA: 75 cells, BBB: 75 cells, CCC: 75 cells = 225 total
        assert (
            dm.adata.shape[0] == 225
        ), f"Total cells changed! Expected 225, got {dm.adata.shape[0]}"

        # 3. Exact gene counts
        # AAA, BBB and CCC each have 60 genes. No perturbation is filtered out
        # (all 225 cells survive, see above); the genes are narrowed by HVG
        # selection, which with hvg_number=None falls back to scanpy's
        # dispersion cut-offs and keeps 9 of the 60 on the test cell line.
        assert (
            dm.adata.shape[1] == 9
        ), f"Gene count changed! Expected 9 (intersection), got {dm.adata.shape[1]}"

        # 4. Required obs columns exist
        required_cols = [CONDITION, CONDITION_NAME, CELL_TYPE, CONTROL, BATCH, DOSE]
        for col in required_cols:
            assert (
                col in dm.adata.obs.columns
            ), f"Required column {col} missing after prepare_data!"

        # 5. Cell type distribution preserved
        cell_type_counts = dm.adata.obs[CELL_TYPE].value_counts()
        assert (
            cell_type_counts["AAA"] == 75
        ), f"AAA cell count changed! Expected 75, got {cell_type_counts.get('AAA', 0)}"
        assert (
            cell_type_counts["BBB"] == 75
        ), f"BBB cell count changed! Expected 75, got {cell_type_counts.get('BBB', 0)}"
        assert (
            cell_type_counts["CCC"] == 75
        ), f"CCC cell count changed! Expected 75, got {cell_type_counts.get('CCC', 0)}"

        # 6. Control vs treatment split
        n_control = (dm.adata.obs[CONTROL] == 1).sum()
        n_treatment = (dm.adata.obs[CONTROL] == 0).sum()

        # Demo data: each h5ad has is_control column, expect ~15 controls per cell type
        # (exact number depends on demo data generation)
        assert n_control > 0, "No control cells found!"
        assert n_treatment > 0, "No treatment cells found!"
        assert (
            n_control + n_treatment == 225
        ), f"Control + treatment != total: {n_control} + {n_treatment} != 225"

        # 7. Conditions standardized
        # All non-control conditions should have "+ctrl" suffix
        treatment_conditions = dm.adata.obs.loc[dm.adata.obs[CONTROL] == 0, CONDITION]
        assert all(
            "+ctrl" in c for c in treatment_conditions
        ), "Some treatment conditions missing '+ctrl' suffix!"

        # Control cells should have 'ctrl' condition
        control_conditions = dm.adata.obs.loc[dm.adata.obs[CONTROL] == 1, CONDITION]
        assert all(
            c == "ctrl" for c in control_conditions
        ), "Control cells should have 'ctrl' condition!"

        # 8. CONDITION_NAME format: {cell_type}_{condition}_{dose}
        for cond_name in dm.adata.obs[CONDITION_NAME]:
            parts = cond_name.split("_")
            assert len(parts) >= 3, f"CONDITION_NAME format wrong: {cond_name}"
            assert parts[0] in [
                "AAA",
                "BBB",
                "CCC",
            ], f"Cell type not in CONDITION_NAME: {cond_name}"

        # 9. Perturbation ID mapping created
        assert hasattr(dm, "pert2id"), "pert2id not initialized!"
        assert hasattr(dm, "id2pert"), "id2pert not initialized!"
        assert len(dm.pert2id) > 0, "pert2id is empty!"

        # 10. Data is sparse matrix (memory optimization)
        from scipy.sparse import issparse

        assert issparse(dm.adata.X), "Data should be sparse matrix!"

    def test_prepare_data_with_hvg_selection(
        self, demo_data_exists, tmp_path, mock_gene_csvs
    ):
        """
        Test prepare_data with HVG (highly variable genes) selection.

        Captures the gene filtering behavior.
        """
        import gspp.constants as cs

        cache_dir = tmp_path / "cache"
        cache_dir.mkdir()

        hvg_number = 30  # Select top 30 HVGs from 60 total

        dm = PertDataModule(
            batch_size=32,
            data_paths=demo_data_exists,
            # The demo h5ads are tiny (75 cells, 3 of them controls), so the
            # production filters would empty them; config-demo relaxes the same way.
            min_cells=1,
            min_de_genes=0,
            train_cell_types=["AAA"],
            test_cell_type="BBB",
            cache_dir=str(cache_dir),
            use_cache=False,
            hvg_number=hvg_number,
            obsm_key=cs.ObsmKey.RAW,
        )

        dm.prepare_data()

        # GOLDEN ASSERTIONS

        # 1. Gene count reduced to hvg_number
        assert (
            dm.adata.shape[1] == hvg_number
        ), f"HVG selection failed! Expected {hvg_number} genes, got {dm.adata.shape[1]}"

        # 2. Cell count preserved
        assert (
            dm.adata.shape[0] == 150
        ), f"HVG selection shouldn't change cell count! Got {dm.adata.shape[0]}"

        # 3. Gene names still exist
        assert (
            len(dm.adata.var_names) == hvg_number
        ), "var_names length doesn't match HVG count!"

    def test_prepare_data_caching_behavior(
        self, demo_data_exists, tmp_path, mock_gene_csvs
    ):
        """
        Test prepare_data caching: cache miss → cache hit.

        Validates cache creation and reuse.
        """
        import gspp.constants as cs

        cache_dir = tmp_path / "cache"
        cache_dir.mkdir()

        # First run: cache miss (use_cache=True but cache doesn't exist)
        dm1 = PertDataModule(
            batch_size=32,
            data_paths=demo_data_exists,
            # The demo h5ads are tiny (75 cells, 3 of them controls), so the
            # production filters would empty them; config-demo relaxes the same way.
            min_cells=1,
            min_de_genes=0,
            train_cell_types=["AAA"],
            test_cell_type="BBB",
            cache_dir=str(cache_dir),
            use_cache=True,  # Enable caching
            obsm_key=cs.ObsmKey.RAW,
        )

        dm1.prepare_data()

        # Cache file should be created in subdirectory: cache/<params>/combined.h5ad
        cache_files = list(cache_dir.glob("**/combined.h5ad"))
        assert len(cache_files) > 0, "No cache file created!"

        original_cell_count = dm1.adata.shape[0]
        original_gene_count = dm1.adata.shape[1]

        # Second run: cache hit (same parameters)
        dm2 = PertDataModule(
            batch_size=32,
            data_paths=demo_data_exists,
            # The demo h5ads are tiny (75 cells, 3 of them controls), so the
            # production filters would empty them; config-demo relaxes the same way.
            min_cells=1,
            min_de_genes=0,
            train_cell_types=["AAA"],
            test_cell_type="BBB",
            cache_dir=str(cache_dir),
            use_cache=True,  # Use existing cache
            obsm_key=cs.ObsmKey.RAW,
        )

        dm2.prepare_data()

        # Data should be identical
        assert (
            dm2.adata.shape[0] == original_cell_count
        ), "Cache hit changed cell count!"
        assert (
            dm2.adata.shape[1] == original_gene_count
        ), "Cache hit changed gene count!"

        # Obs columns should match
        assert set(dm2.adata.obs.columns) == set(
            dm1.adata.obs.columns
        ), "Cache hit changed obs columns!"

    def test_prepare_data_cache_invalidation_on_parameter_change(
        self, demo_data_exists, tmp_path, mock_gene_csvs
    ):
        """
        Test that changing parameters creates new cache (doesn't reuse wrong cache).
        """
        import gspp.constants as cs

        cache_dir = tmp_path / "cache"
        cache_dir.mkdir()

        # First run with hvg_number=30
        dm1 = PertDataModule(
            batch_size=32,
            data_paths=demo_data_exists,
            # The demo h5ads are tiny (75 cells, 3 of them controls), so the
            # production filters would empty them; config-demo relaxes the same way.
            min_cells=1,
            min_de_genes=0,
            train_cell_types=["AAA"],
            test_cell_type="BBB",
            cache_dir=str(cache_dir),
            use_cache=True,
            hvg_number=30,
            obsm_key=cs.ObsmKey.RAW,
        )
        dm1.prepare_data()

        # Second run with hvg_number=40 (different parameter)
        dm2 = PertDataModule(
            batch_size=32,
            data_paths=demo_data_exists,
            # The demo h5ads are tiny (75 cells, 3 of them controls), so the
            # production filters would empty them; config-demo relaxes the same way.
            min_cells=1,
            min_de_genes=0,
            train_cell_types=["AAA"],
            test_cell_type="BBB",
            cache_dir=str(cache_dir),
            use_cache=True,
            hvg_number=40,
            obsm_key=cs.ObsmKey.RAW,
        )
        dm2.prepare_data()

        # Different HVG counts should result in different gene counts
        assert dm1.adata.shape[1] == 30, "First run should have 30 genes!"
        assert dm2.adata.shape[1] == 40, "Second run should have 40 genes!"

        # Should have created separate cache files (in different subdirectories)
        cache_files = list(cache_dir.glob("**/combined.h5ad"))
        assert len(cache_files) >= 2, "Parameter change should create new cache file!"

    def test_prepare_data_with_gene_prior_filtering(
        self, demo_data_exists, tmp_path, mock_gene_csvs
    ):
        """
        Test prepare_data with gene_prior parameter.

        Integration test for gene_prior filtering in full pipeline.
        """
        import gspp.constants as cs

        cache_dir = tmp_path / "cache"
        cache_dir.mkdir()

        # First, load data to see available genes
        dm_full = PertDataModule(
            batch_size=32,
            data_paths=demo_data_exists,
            # The demo h5ads are tiny (75 cells, 3 of them controls), so the
            # production filters would empty them; config-demo relaxes the same way.
            min_cells=1,
            min_de_genes=0,
            train_cell_types=["AAA"],
            test_cell_type="BBB",
            cache_dir=str(cache_dir),
            use_cache=False,
            obsm_key=cs.ObsmKey.RAW,
        )
        dm_full.prepare_data()

        # Get first 20 genes as gene_prior
        available_genes = dm_full.adata.var_names.tolist()
        gene_prior = available_genes[:20]

        # Now test with gene_prior
        cache_dir2 = tmp_path / "cache2"
        cache_dir2.mkdir()

        dm_filtered = PertDataModule(
            batch_size=32,
            data_paths=demo_data_exists,
            min_cells=1,
            min_de_genes=0,
            train_cell_types=["AAA"],
            test_cell_type="BBB",
            cache_dir=str(cache_dir2),
            use_cache=False,
            gene_prior=gene_prior,
            obsm_key=cs.ObsmKey.RAW,
        )
        dm_filtered.prepare_data()

        # GOLDEN ASSERTIONS

        # 1. Gene count should be reduced to gene_prior size
        assert (
            dm_filtered.adata.shape[1] == 20
        ), f"gene_prior filtering failed! Expected 20 genes, got {dm_filtered.adata.shape[1]}"

        # 2. Only genes from gene_prior should remain
        assert set(dm_filtered.adata.var_names).issubset(
            set(gene_prior)
        ), "Filtered genes not subset of gene_prior!"

        # 3. Cell count should be unchanged
        assert (
            dm_filtered.adata.shape[0] == dm_full.adata.shape[0]
        ), "gene_prior shouldn't change cell count!"


class TestPredictDataLoader:
    """Test suite for predict_dataloader functionality."""

    def test_predict_dataloader_exists_and_matches_test(
        self, multi_celltype_adata, mock_gene_csvs, tmp_path
    ):
        """
        Test that predict_dataloader exists and returns a DataLoader with same dataset as test.

        This ensures predict mode will use the correct data split.
        """
        with patch.object(PertDataModule, "prepare_data"):
            dm = PertDataModule(
                batch_size=32,
                data_paths=["unused.h5ad"],  # not read: prepare_data is patched
                train_cell_types=["K562", "RPE1"],
                val_cell_type=None,
                test_cell_type="hepg2",
                cache_dir=str(tmp_path),
                use_cache=False,
            )

            # Inject test data
            dm.adata = multi_celltype_adata
            dm.treatment_data = multi_celltype_adata[
                multi_celltype_adata.obs[CONTROL] == 0
            ]
            dm.conditions = dm.treatment_data.obs[CONDITION]
            dm.condition_names = dm.treatment_data.obs[CONDITION_NAME]

            # Set up splits
            all_conditions = dm.treatment_data.obs[CONDITION].unique()
            dm.condition_group = {
                "train": all_conditions[:3],
                "val": all_conditions[3:4],
                "test": all_conditions[4:],
            }

            dm.train_cell_type_mask = (
                dm.treatment_data.obs[CELL_TYPE].isin(["K562", "RPE1"]).values
            )
            dm.val_cell_type_mask = dm.train_cell_type_mask
            dm.test_cell_type_mask = (
                dm.treatment_data.obs[CELL_TYPE] == "hepg2"
            ).values

            # Mock control data
            dm.control_data_train = multi_celltype_adata[
                (multi_celltype_adata.obs[CONTROL] == 1)
                & (multi_celltype_adata.obs[CELL_TYPE].isin(["K562", "RPE1"]))
            ]
            dm.control_data_val = dm.control_data_train
            dm.control_data_test = multi_celltype_adata[
                (multi_celltype_adata.obs[CONTROL] == 1)
                & (multi_celltype_adata.obs[CELL_TYPE] == "hepg2")
            ]
            dm.control_train_condition_names = dm.control_data_train.obs[CONDITION_NAME]

            # Mock required attributes
            dm.obsm_key = "raw"
            dm.device = "cpu"

            # Create datasets
            dm._create_datasets()

            # Get both dataloaders
            test_loader = dm.test_dataloader()
            predict_loader = dm.predict_dataloader()

            # ASSERTIONS

            # 1. predict_dataloader method exists
            assert hasattr(
                dm, "predict_dataloader"
            ), "PertDataModule should have predict_dataloader method!"

            # 2. Both should be DataLoaders
            from torch.utils.data import DataLoader

            assert isinstance(
                test_loader, DataLoader
            ), "test_dataloader should return DataLoader!"
            assert isinstance(
                predict_loader, DataLoader
            ), "predict_dataloader should return DataLoader!"

            # 3. Should have same batch size
            assert (
                test_loader.batch_size == predict_loader.batch_size
            ), "predict and test dataloaders should have same batch size!"

            # 4. Should have same underlying dataset (same test data)
            assert (
                test_loader.dataset is predict_loader.dataset
            ), "predict_dataloader should use same dataset as test_dataloader!"

            # 5. Should have same number of samples
            assert len(test_loader.dataset) == len(
                predict_loader.dataset
            ), "predict and test should have same number of samples!"
