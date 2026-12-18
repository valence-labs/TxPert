# Path Configuration Setup

External data resolves from one base path:

```bash
export GSP_BASE_PATH=/path/to/your/txpert/data
```

Add it to your `~/.bashrc` or `~/.zshrc` to make it permanent. Unset, it
defaults to the repository's own `data/` directory.

If your data already lives elsewhere, symlink it into the structure below rather
than copying it.

## Expected Directory Structure

```
$GSP_BASE_PATH/
├── graphs/            # Knowledge graphs (string/v11.5.parquet)
├── public_release/    # Released data and checkpoints, fetched on first use
└── cache/             # Processed h5ad files and checkpoints/
```

Graphs are read from `<graph.cache_dir>/graphs/`, and `graph.cache_dir` defaults
to `$GSP_BASE_PATH`. Both shipped graphs (`string/v11.5.parquet` and
`go/go_top_50.csv`) fall back to the repository's own `data/graphs/`, so pointing
`GSP_BASE_PATH` elsewhere does not make them disappear; put a file at the same
relative path under your base path to override one. The `dense` graph needs no
file.

Missing cache directories are created on the first run. Set
`GSP_SKIP_PATH_VALIDATION=1` to turn that off.

The repo's own `data/` directory (the gears gene sets, the `go_top_50` graph and
the synthetic demo datasets under `data/demo/`) is checked into git and is always
read from the repository, even when `GSP_BASE_PATH` points elsewhere.

`public_release/` can be moved on its own with `TXPERT_PUBLIC_DATA_DIR`.
