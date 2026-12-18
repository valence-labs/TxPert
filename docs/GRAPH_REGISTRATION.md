# Graph Registration Guide

Add custom graph types without modifying source code.

## Selecting graphs

```bash
python main.py graph.graph_cfg=string
python main.py graph.graph_cfg='[string,go_top_50]'
python main.py graph.graph_cfg='{"graph1": {"graph_type": "string", "reduce2perts": true}}'
```

## Built-in Graph Types

| Type | Description |
|------|-------------|
| `string` | STRING protein-protein interactions (v11.5) |
| `go_top_50` | Top 50 Gene Ontology terms |
| `dense` | Fully connected |

`go_top_50` is shipped with the repo as `data/graphs/go/go_top_50.csv` and
`dense` needs no file. `string` is read from `<graph.cache_dir>/graphs/`, which
defaults to `$GSP_BASE_PATH/graphs/`; see `docs/PATH_SETUP.md`.

## Registering a custom graph

In a config (or the equivalent `graph.custom_graphs=...` override):

```yaml
graph:
  custom_graphs:
    my_ppi_network:
      format: csv            # csv, parquet, pickle, or pickle_large (>1GB)
      path: /path/to/my_ppi.csv
      reduce2perts: true     # keep only edges between perturbation genes
      reduce2positive: false # keep only positive weights
      norm_weights: false    # normalize weights to [0,1]
      mode: top_50           # edge selection, see below
  graph_cfg:
    graph1: {graph_type: my_ppi_network}
    graph2: {graph_type: string}      # built-in and custom can be mixed
```

For graph construction that a file cannot express, register a loader returning
`(edge_index, edge_weight, pert2id)`:

```python
from gspp.registry import graph_registry
graph_registry.register("my_custom_graph", my_loader_func)
```

To see what is registered: `graph_registry.get_all_types()`.

## Expected file format

An edge list whose endpoint columns are one of `regulator`/`target`,
`source`/`target`, or `gene1`/`gene2`, plus a weight column named `weight`,
`similarity` or `importance`:

```csv
regulator,target,weight
BRCA1,TP53,0.95
TP53,MDM2,0.87
```

## Edge selection (`mode`)

Unset, every edge is kept.

- `top_N` — per target gene, the N highest-weighted edges
- `threshold_X` — per target gene, edges with weight >= X

- `percentile_X` — edges at or above the X-th percentile (0-100), so
  `percentile_95` keeps the top 5%
- `cossim-threshold_X` — for cosine-similarity networks, edges above X/100
  (X between 10 and 100); `cossim_threshold_X` is accepted as the same mode

`percentile` and `cossim-threshold` also take an `-abs` suffix
(`percentile-abs_95`), which selects on absolute weight. `pickle_large` files
are filtered while they are read, so they require a `mode`; to apply one mode
per chunk and another to the assembled network, write them as
`<chunked_mode>/<mode>`.
