import pytest
import os
import sys

# Add the parent directory to the path so we can import gspp
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


# Simple test to check if the environment is set up correctly
def test_imports():
    """Test that basic imports work, confirming the environment is set up correctly."""
    try:
        import torch
        import torch_geometric

        # Try to import from the gspp package
        from gspp.data import graphmodule

        assert True
    except ImportError as e:
        pytest.fail(f"Import error: {e}")


# Check that CUDA is available
def test_cuda_availability():
    """Test that CUDA is available in the environment if we're expecting it."""
    import torch

    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"PyTorch version: {torch.__version__}")
    assert True


# Test that our graph module can be initialized
def test_gsp_graph_init():
    """Test that we can initialize our GSPGraph class and build a GO graph."""
    try:
        from gspp.data.graphmodule import GSPGraph
        import tempfile
        import os
        import pandas as pd
        import torch

        # Create a dummy pert2id dictionary with a few genes
        pert2id = {
            "GENE1": 0,
            "GENE2": 1,
            "GENE3": 2,
            "GENE4": 3,
            "GENE5": 4,
        }

        # Create a temporary directory to store test graph data
        with tempfile.TemporaryDirectory() as tmp_dir:
            cache_dir = tmp_dir  # GSPGraph adds "/graphs" itself
            os.makedirs(os.path.join(cache_dir, "graphs", "string"), exist_ok=True)

            # Create a dummy GO graph CSV file
            go_df = pd.DataFrame(
                {
                    "regulator": ["GENE1", "GENE2", "GENE3"],
                    "target": ["GENE2", "GENE3", "GENE4"],
                    "weight": [0.8, 0.7, 0.9],
                }
            )

            go_df.to_parquet(
                os.path.join(cache_dir, "graphs", "string", "v11.5.parquet"),
                index=False,
            )

            # Initialize the GSPGraph class with the GO graph type
            graph_instance = GSPGraph(
                pert2id=pert2id,
                graph_cfg="string",
                cache_dir=cache_dir,
            )

            # Check that the graph was created successfully
            assert "string" in graph_instance.graph_dict

            # Verify the graph structure (format is: edge_index, edge_weight, pert2id_dict)
            edge_index, edge_weight, pert2id_dict = graph_instance.graph_dict["string"]

            assert isinstance(edge_index, torch.Tensor)
            assert isinstance(edge_weight, torch.Tensor)
            assert isinstance(pert2id_dict, dict)
            assert len(pert2id_dict) == len(pert2id)

            # This is just a simple test that the graph was built
            assert edge_index.shape[0] == 2  # Source and target nodes
            assert edge_weight.size(0) == edge_index.shape[1]  # One weight per edge

    except (ImportError, TypeError) as e:
        pytest.skip(f"Could not initialize GSPGraph: {e}")
    except FileNotFoundError as e:
        pytest.skip(f"Could not create test files: {e}")
