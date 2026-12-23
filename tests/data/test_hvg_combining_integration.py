"""
Integration tests for dataset combining, HVG selection, imputation, and
cache-key construction.

These act as a refactor safety net for the data-handling pipeline: they pin
order-sensitive behaviour (which dataset HVGs are drawn from), transformation
correctness/idempotency (lowest-value imputation), and cache invalidation.
"""

import pytest
import numpy as np
import anndata as ad
import scanpy as sc

from gspp.data.datamodule import PertDataModule


def _make_structured_adata(cell_type, gene_names, variable_idx, n_obs=200, seed=0):
    """Build a count AnnData with controlled per-gene variance.

    Genes whose index is in ``variable_idx`` are drawn with high overdispersion
    (geometric-like), the rest with low overdispersion, at the same mean. This
    makes HVG selection predictable enough to assert *which* dataset the HVGs
    were drawn from, without depending on the exact gene ranking.
    """
    rng = np.random.default_rng(seed)
    variable = set(variable_idx)
    mu = 50.0
    n_obs = int(n_obs)
    X = np.empty((n_obs, len(gene_names)), dtype=np.float32)
    for j in range(len(gene_names)):
        # Same mean mu; n=1 -> variance ~mu+mu^2 (high), n=100 -> ~mu+mu^2/100 (low).
        n_param = 1 if j in variable else 100
        X[:, j] = rng.negative_binomial(n_param, n_param / (n_param + mu), size=n_obs)

    adata = ad.AnnData(X)
    adata.var_names = list(gene_names)
    # As in _make_structured_adata's counterpart: the readers normalize + log1p
    # before HVG selection, so the fixture has to be on the same scale.
    sc.pp.normalize_total(adata, target_sum=4000)
    sc.pp.log1p(adata)
    n_ctrl = n_obs // 2
    n_pert = n_obs - n_ctrl
    adata.obs["condition"] = ["ctrl"] * n_ctrl + ["pert"] * n_pert
    adata.obs["condition_name"] = [f"{cell_type}_ctrl_1+1"] * n_ctrl + [
        f"{cell_type}_GENE{i}_1+1" for i in range(n_pert)
    ]
    adata.obs["cell_type"] = cell_type
    adata.obs["perturbation"] = ["ctrl"] * n_ctrl + [f"GENE{i}" for i in range(n_pert)]
    return adata


@pytest.fixture
def mock_adata_factory():
    """
    Factory to create synthetic AnnData objects with controlled gene sets.

    Returns a callable that creates AnnData with specified gene names.
    """

    def _create_adata(cell_type: str, gene_names: list, n_obs: int = 100):
        """
        Create synthetic AnnData matching read_generic_datasets output structure:
        normalized and log1p-transformed, as the readers hand it to the
        combine/HVG steps under test.

        Args:
            cell_type: Cell type name (e.g., 'K562', 'RPE1')
            gene_names: List of gene names to use as var_names
            n_obs: Number of observations (cells)

        Returns:
            AnnData with random expression data and proper annotations
        """
        n_vars = len(gene_names)

        # Create count-like data (positive integers) with realistic count distribution
        # Use negative binomial to simulate RNA-seq counts
        mu = np.random.uniform(50, 200, n_vars)  # Mean expression per gene
        X = np.random.negative_binomial(
            10, 10 / (10 + mu), size=(n_obs, n_vars)
        ).astype(np.float32)

        adata = ad.AnnData(X)
        adata.var_names = gene_names
        # The readers normalize + log1p before combining; HVG selection runs on
        # that, so the fixture has to be on the same scale.
        sc.pp.normalize_total(adata, target_sum=4000)
        sc.pp.log1p(adata)

        # Add required observations
        n_ctrl = n_obs // 2
        n_pert = n_obs - n_ctrl
        adata.obs["condition"] = ["ctrl"] * n_ctrl + ["pert"] * n_pert
        adata.obs["condition_name"] = [f"{cell_type}_ctrl_1+1"] * n_ctrl + [
            f"{cell_type}_GENE{i}_1+1" for i in range(n_pert)
        ]
        adata.obs["cell_type"] = cell_type
        adata.obs["perturbation"] = ["ctrl"] * n_ctrl + [
            f"GENE{i}" for i in range(n_pert)
        ]

        return adata

    return _create_adata


class TestCombineWithMethodHVGSelection:
    """Test that _combine_with_method produces correct HVG selection."""

    def test_hvg_selection_from_test_adata(self, mock_adata_factory):
        """
        Test that HVG is selected from test_adata (not train) when test_adata is provided.

        With intersect strategy and same genes, the final genes should be HVGs from test.
        """
        # Setup: all datasets have same genes for cleaner test
        test_genes = [f"gene_{i}" for i in range(100)]
        train1_genes = [f"gene_{i}" for i in range(100)]
        train2_genes = [f"gene_{i}" for i in range(100)]

        # Create datasets
        test_adata = mock_adata_factory(
            "hepg2", test_genes, n_obs=200
        )  # More cells for stable HVG
        train1_adata = mock_adata_factory("K562", train1_genes, n_obs=200)
        train2_adata = mock_adata_factory("RPE1", train2_genes, n_obs=200)

        # Verify that all datasets have 100 genes
        assert test_adata.n_vars == 100
        assert train1_adata.n_vars == 100
        assert train2_adata.n_vars == 100

        dm = PertDataModule(
            data_paths=["unused.h5ad"],  # not read: these tests call helpers directly
            test_cell_type="hepg2",
            train_cell_types=["K562", "RPE1"],
            combine_strategy="intersect",
            hvg_number=50,
            use_cache=False,
            debug=True,
        )

        combined_adata = dm._combine_with_method(
            test_adata.copy(),
            None,  # val_adata
            [train1_adata.copy(), train2_adata.copy()],
        )

        # With intersect and same genes, should have exactly 50 HVGs
        assert (
            combined_adata.n_vars == 50
        ), f"Expected 50 HVGs with intersect strategy, got {combined_adata.n_vars}"

        # All resulting genes should be from the test dataset gene set
        actual_hvgs = set(combined_adata.var_names.tolist())
        assert actual_hvgs.issubset(
            set(test_genes)
        ), "All HVGs should be from test_adata gene set"

    def test_hvg_selection_intersect_is_subset_of_test(self, mock_adata_factory):
        """
        Test that with intersect strategy, HVG is selected from test_adata and then intersected.

        The final genes should be in the intersection of all datasets.
        """
        # Test: genes 0-99
        # Train1: genes 0-149
        # Train2: genes 50-199
        # Intersection of all: genes 50-99 (50 genes)
        test_genes = [f"gene_{i}" for i in range(100)]
        train1_genes = [f"gene_{i}" for i in range(150)]
        train2_genes = [f"gene_{i}" for i in range(50, 200)]

        test_adata = mock_adata_factory("hepg2", test_genes, n_obs=200)
        train1_adata = mock_adata_factory("K562", train1_genes, n_obs=200)
        train2_adata = mock_adata_factory("RPE1", train2_genes, n_obs=200)

        dm = PertDataModule(
            data_paths=["unused.h5ad"],  # not read: these tests call helpers directly
            test_cell_type="hepg2",
            train_cell_types=["K562", "RPE1"],
            combine_strategy="intersect",
            hvg_number=50,
            use_cache=False,
            debug=True,
        )

        combined_adata = dm._combine_with_method(
            test_adata.copy(), None, [train1_adata.copy(), train2_adata.copy()]
        )

        actual_hvgs = set(combined_adata.var_names.tolist())

        # Final genes should be in the intersection of all train datasets and test (50-99)
        train_intersection = (
            set(train1_genes)
            .intersection(set(train2_genes))
            .intersection(set(test_genes))
        )
        assert actual_hvgs.issubset(train_intersection), (
            f"Intersect strategy genes should be in intersection of all datasets.\n"
            f"Expected subset of {len(train_intersection)} genes, got {len(actual_hvgs)} genes.\n"
            f"Genes outside intersection: {actual_hvgs - train_intersection}"
        )

        # Should have at most 50 genes (requested HVG number or intersection size, whichever is smaller)
        assert (
            combined_adata.n_vars <= 50
        ), f"Expected at most 50 HVGs, got {combined_adata.n_vars}"

        # All genes should be from test dataset range (0-99)
        assert all(
            int(g.split("_")[1]) < 100 for g in actual_hvgs
        ), "All genes should be from test_adata range"

    def test_hvg_selection_from_train_when_single_celltype(self, mock_adata_factory):
        """
        Test HVG selection when training on single cell type (test==train).

        This simulates the single cell line case where test_adata is train_adata.
        """
        # Setup: single cell type dataset
        train_genes = [f"gene_{i}" for i in range(100)]
        train_adata = mock_adata_factory("K562", train_genes, n_obs=100)

        dm = PertDataModule(
            data_paths=["unused.h5ad"],  # not read: these tests call helpers directly
            test_cell_type="K562",
            train_cell_types=["K562"],  # single cell line: test == train
            combine_strategy="intersect",
            hvg_number=50,
            use_cache=False,
            debug=True,
        )

        # In single cell line case, _combine_with_method is called with empty train list
        # and None as test (the test data becomes the "train" internally)
        combined_adata = dm._combine_with_method(
            None,  # test_adata (None in single cell line case)
            None,  # val_adata
            [train_adata.copy()],  # train is actually the test cell type
        )

        # Should have exactly 50 HVG genes selected from the single dataset
        assert (
            combined_adata.n_vars == 50
        ), f"Expected 50 HVGs, got {combined_adata.n_vars}"

    def test_hvg_number_edge_cases(self, mock_adata_factory):
        """Test HVG selection when hvg_number is larger than available genes."""
        # Setup: test dataset with only 20 genes
        test_genes = [f"gene_{i}" for i in range(20)]
        train_genes = [f"gene_{i}" for i in range(100)]

        test_adata = mock_adata_factory("hepg2", test_genes, n_obs=100)
        train_adata = mock_adata_factory("K562", train_genes, n_obs=100)

        dm = PertDataModule(
            data_paths=["unused.h5ad"],  # not read: these tests call helpers directly
            test_cell_type="hepg2",
            train_cell_types=["K562"],
            combine_strategy="intersect",
            hvg_number=5000,  # Much larger than available genes
            use_cache=False,
            debug=True,
        )

        combined_adata = dm._combine_with_method(
            test_adata.copy(), None, [train_adata.copy()]  # val_adata
        )

        # Should select all 20 available genes from test_adata
        assert (
            combined_adata.n_vars == 20
        ), f"Expected all 20 genes when hvg_number > available, got {combined_adata.n_vars}"

        # All genes should be from test_adata
        assert set(combined_adata.var_names) == set(test_genes)

    def test_dimension_checks_all_strategies(self, mock_adata_factory):
        """Test that combine strategies produce expected dimensions."""
        # Create datasets with known overlaps
        # Test: 0-99 (100 genes)
        # Train1: 0-149 (150 genes)
        # Train2: 50-199 (150 genes)
        # Intersection: 50-99 (50 genes)
        # Union: 0-199 (200 genes)

        test_genes = [f"gene_{i}" for i in range(100)]
        train1_genes = [f"gene_{i}" for i in range(150)]
        train2_genes = [f"gene_{i}" for i in range(50, 200)]

        test_adata = mock_adata_factory("hepg2", test_genes, n_obs=100)
        train1_adata = mock_adata_factory("K562", train1_genes, n_obs=100)
        train2_adata = mock_adata_factory("RPE1", train2_genes, n_obs=100)

        # Test intersect: should have 50 genes (intersection)
        dm_intersect = PertDataModule(
            data_paths=["unused.h5ad"],  # not read: these tests call helpers directly
            test_cell_type="hepg2",
            train_cell_types=["K562", "RPE1"],
            combine_strategy="intersect",
            hvg_number=5000,  # Large to avoid HVG filtering
            use_cache=False,
            debug=True,
        )
        combined_intersect = dm_intersect._combine_with_method(
            test_adata.copy(),
            None,  # val_adata
            [train1_adata.copy(), train2_adata.copy()],
        )
        assert (
            combined_intersect.n_vars == 50
        ), f"Intersect should have 50 genes, got {combined_intersect.n_vars}"

        # Test impute_zero: should have 200 genes (union), no NaN
        dm_zero = PertDataModule(
            data_paths=["unused.h5ad"],  # not read: these tests call helpers directly
            test_cell_type="hepg2",
            train_cell_types=["K562", "RPE1"],
            combine_strategy="impute_zero",
            hvg_number=5000,
            use_cache=False,
            debug=True,
        )
        combined_zero = dm_zero._combine_with_method(
            test_adata.copy(),
            None,  # val_adata
            [train1_adata.copy(), train2_adata.copy()],
        )
        assert (
            combined_zero.n_vars == 200
        ), f"Impute zero should have 200 genes, got {combined_zero.n_vars}"
        # Check no NaN values
        X_zero = (
            combined_zero.X.toarray()
            if hasattr(combined_zero.X, "toarray")
            else combined_zero.X
        )
        assert not np.isnan(X_zero).any(), "Impute zero should have no NaN values"

        # Test impute_lowest: should have 200 genes (union), no NaN
        dm_lowest = PertDataModule(
            data_paths=["unused.h5ad"],  # not read: these tests call helpers directly
            test_cell_type="hepg2",
            train_cell_types=["K562", "RPE1"],
            combine_strategy="impute_lowest",
            hvg_number=5000,
            use_cache=False,
            debug=True,
        )
        combined_lowest = dm_lowest._combine_with_method(
            test_adata.copy(),
            None,  # val_adata
            [train1_adata.copy(), train2_adata.copy()],
        )
        assert (
            combined_lowest.n_vars == 200
        ), f"Impute lowest should have 200 genes, got {combined_lowest.n_vars}"
        # Check no NaN values
        X_lowest = (
            combined_lowest.X.toarray()
            if hasattr(combined_lowest.X, "toarray")
            else combined_lowest.X
        )
        assert not np.isnan(X_lowest).any(), "Impute lowest should have no NaN values"

    def test_hvg_source_is_test_not_train(self):
        """
        HVGs must be selected from test_adata, and independently of train order.

        This pins the order-sensitive wiring in _combine_with_method: when a
        test_adata is provided, HVGs come from it alone (not the training data),
        so a refactor that switches the HVG source or lets train order leak in
        will be caught here.
        """
        genes = [f"gene_{i}" for i in range(100)]
        # Disjoint variable-gene sets so HVGs-from-test != HVGs-from-train.
        test_adata = _make_structured_adata("hepg2", genes, range(0, 50), seed=1)
        train1 = _make_structured_adata("K562", genes, range(50, 100), seed=2)
        train2 = _make_structured_adata("RPE1", genes, range(50, 100), seed=3)

        dm = PertDataModule(
            data_paths=["unused.h5ad"],  # not read: these tests call helpers directly
            test_cell_type="hepg2",
            train_cell_types=["K562", "RPE1"],
            combine_strategy="intersect",
            hvg_number=50,
            use_cache=False,
            debug=True,
        )

        hvg_from_test = set(dm._get_highly_variable_genes(test_adata.copy()))
        train_concat = ad.concat([train1.copy(), train2.copy()], join="inner")
        hvg_from_train = set(dm._get_highly_variable_genes(train_concat))

        # Fixture sanity: the two sources genuinely disagree, so the check below
        # is not vacuously true.
        assert (
            hvg_from_test != hvg_from_train
        ), "Test fixture is degenerate: test and train imply the same HVGs"

        combined = dm._combine_with_method(
            test_adata.copy(), None, [train1.copy(), train2.copy()]
        )
        assert (
            set(combined.var_names) == hvg_from_test
        ), "HVGs must be selected from test_adata, not the training data"

        # Reordering the training datasets must not change the selected genes.
        combined_swapped = dm._combine_with_method(
            test_adata.copy(), None, [train2.copy(), train1.copy()]
        )
        assert set(combined_swapped.var_names) == set(
            combined.var_names
        ), "HVG selection must be invariant to training dataset order"


class TestImputeLowestValues:
    """Direct unit tests for _impute_lowest_values transformation correctness."""

    def _dm(self):
        return PertDataModule(
            data_paths=["unused.h5ad"],  # not read: these tests call helpers directly
            test_cell_type="hepg2",
            train_cell_types=["K562"],
            combine_strategy="impute_lowest",
            hvg_number=50,
            use_cache=False,
            debug=True,
        )

    @staticmethod
    def _nan_fixture():
        # Per-gene (column) minima of the non-NaN entries: [1, 5, 3].
        return np.array(
            [[1.0, np.nan, 3.0], [2.0, 5.0, np.nan], [np.nan, 7.0, 4.0]],
            dtype=np.float32,
        )

    def test_fills_nan_with_per_gene_minimum(self):
        """Missing entries are replaced with the column min; others untouched."""
        dm = self._dm()
        result = dm._impute_lowest_values(ad.AnnData(self._nan_fixture()))
        out = (
            result.X.toarray() if hasattr(result.X, "toarray") else np.asarray(result.X)
        )

        expected = np.array(
            [[1.0, 5.0, 3.0], [2.0, 5.0, 3.0], [1.0, 7.0, 4.0]],
            dtype=np.float32,
        )
        assert not np.isnan(out).any(), "Imputation must leave no NaN values"
        np.testing.assert_array_equal(out, expected)

    def test_is_idempotent(self):
        """
        Re-imputing an already-imputed matrix is a no-op.

        _combine_with_method can run imputation more than once across the
        pipeline; this guarantees a second pass cannot shift values (which would
        otherwise compute minima over previously-imputed data).
        """
        dm = self._dm()
        once = dm._impute_lowest_values(ad.AnnData(self._nan_fixture()))
        once_arr = (
            once.X.toarray() if hasattr(once.X, "toarray") else np.asarray(once.X)
        )

        twice = dm._impute_lowest_values(ad.AnnData(once_arr.copy()))
        twice_arr = (
            twice.X.toarray() if hasattr(twice.X, "toarray") else np.asarray(twice.X)
        )

        np.testing.assert_array_equal(once_arr, twice_arr)


class TestDatasetIdentifierCacheKey:
    """The cache identifier must change whenever it would change the data."""

    def _dm(self, **overrides):
        params = dict(
            data_paths=["unused.h5ad"],  # not read: these tests call helpers directly
            test_cell_type="hepg2",
            train_cell_types=["K562"],
            combine_strategy="intersect",
            hvg_number=50,
            use_cache=False,
            debug=True,
        )
        params.update(overrides)
        return PertDataModule(**params)

    @pytest.mark.parametrize(
        "field,value",
        [
            ("combine_strategy", "impute_zero"),
            ("hvg_number", 123),
            ("target_sum", 9999),
        ],
    )
    def test_identifier_changes_with_output_affecting_params(self, field, value):
        base = self._dm().get_dataset_identifier()
        changed = self._dm(**{field: value}).get_dataset_identifier()
        assert base != changed, f"Cache id must change when {field} changes"

    @pytest.mark.parametrize(
        "field,value",
        [
            ("min_cells", 999),
            ("min_de_genes", 999),
        ],
    )
    def test_identifier_changes_with_filtering_params(self, field, value):
        base = self._dm().get_dataset_identifier()
        changed = self._dm(**{field: value}).get_dataset_identifier()
        assert base != changed, f"Cache id must change when {field} changes"

    @pytest.mark.parametrize(
        "field,value",
        [
            ("val_cell_type", "jurkat"),
            ("xtraining_strategy", "train_together_implicit"),
            ("combine_strategy", "impute_zero"),
            ("hvg_number", 123),
            ("target_sum", 9999),
            ("min_cells", 999),
            ("min_de_genes", 999),
            ("pert_effect_filter", "knockdown"),
            ("min_pert_effect", 0.9),
        ],
    )
    def test_generic_identifier_changes_with_data_affecting_params(self, field, value):
        generic = dict(datasource="generic", data_paths=["/tmp/a.h5ad"])
        base = self._dm(**generic).get_dataset_identifier()
        changed = self._dm(**generic, **{field: value}).get_dataset_identifier()
        assert base != changed, f"Generic cache id must change when {field} changes"
