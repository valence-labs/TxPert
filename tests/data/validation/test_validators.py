def test_shared_control_label_is_reported_by_the_cross_row_check():
    """A row-level schema cannot see this: every row is well formed alone."""
    import pandas as pd
    from gspp.data.validation.validators import check_control_labels_are_distinct

    df = pd.DataFrame(
        {
            "gene_name": ["BRCA1+ctrl"] * 4,
            "is_control": [True, True, False, False],
        }
    )
    assert check_control_labels_are_distinct(df) == ["BRCA1+ctrl"]


def test_distinct_control_labels_pass_the_cross_row_check():
    import pandas as pd
    from gspp.data.validation.validators import check_control_labels_are_distinct

    df = pd.DataFrame(
        {
            "gene_name": ["ctrl", "ctrl", "BRCA1+ctrl", "BRCA1+ctrl"],
            "is_control": [True, True, False, False],
        }
    )
    assert check_control_labels_are_distinct(df) == []


def test_cross_row_check_reads_the_preprocessed_control_column():
    """Preprocessing consumes is_control and leaves control (0/1)."""
    import pandas as pd
    from gspp.data.validation.validators import check_control_labels_are_distinct

    df = pd.DataFrame(
        {
            "gene_name": ["BRCA1+ctrl"] * 4,
            "control": [1, 1, 0, 0],
        }
    )
    assert check_control_labels_are_distinct(df) == ["BRCA1+ctrl"]


def test_cross_row_check_does_not_raise_on_an_unreadable_control_column():
    """validate_preprocessed_data warns; it must not raise on bad input.

    The row validator reports a control of NaN or "invalid"; the cross-row
    check must not turn that into an exception out of a warn-only function.
    """
    import numpy as np
    import pandas as pd
    from gspp.data.validation.validators import check_control_labels_are_distinct

    for bad in ("invalid", np.nan):
        df = pd.DataFrame(
            {
                "gene_name": ["BRCA1+ctrl"] * 2,
                "control": [bad, 0],
            }
        )
        assert check_control_labels_are_distinct(df) == []


def test_validate_preprocessed_data_warns_rather_than_raising():
    import numpy as np
    import pandas as pd
    import scanpy as sc
    from gspp.data.validation.validators import validate_preprocessed_data

    obs = pd.DataFrame(
        {
            "gene_name": ["BRCA1"] * 2,
            "cell_line": ["K562"] * 2,
            "condition": ["BRCA1+ctrl"] * 2,
            "dose": ["1+1"] * 2,
            "control": ["invalid", 0],
            "batch": [1, 1],
            "condition_name": ["K562_BRCA1+ctrl_1+1"] * 2,
        }
    )
    adata = sc.AnnData(X=np.zeros((2, 1), dtype=np.float32), obs=obs)
    assert validate_preprocessed_data(adata) is False
