"""
The ``preprocessed`` datasource and the released-checkpoint flow (``configs/pretrained``).

A tiny synthetic dataset is run through the generic pipeline once and exported the
way the released Zenodo data is laid out (``<task>/de_adata_test.h5ad`` plus
``<task>/splits/{train_test_split,subgroup}.pkl``). On that, the pretrained configs
are exercised end to end: train a checkpoint, then ``mode=test`` and
``mode=predict`` from it, i.e. without a preceding fit.
"""

from __future__ import annotations

import glob
import hashlib
import importlib.util
import io
import os
import pickle
import zipfile
from pathlib import Path

import anndata as ad
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

import gspp.constants as cs
import gspp.public_data as public_data
from gspp.data.datamodule import DE_UNS_KEY, PertDataModule, _get_id2pert
from main import train

REPO = Path(__file__).resolve().parents[1]
TASK = "K562_single_cell_line"

_spec = importlib.util.spec_from_file_location(
    "_generic_cov_helpers", REPO / "tests" / "data" / "test_generic_graph_coverage.py"
)
_helpers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_helpers)


@pytest.fixture(autouse=True)
def _local_dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(cs, "CACHE_DIR", tmp_path / "gsp_cache")
    monkeypatch.setattr(cs, "CHECKPOINT_DIR", tmp_path / "gsp_cache" / "checkpoints")
    monkeypatch.setattr(cs, "PUBLIC_DATA_DIR", tmp_path / "public")
    os.environ.setdefault("WANDB_MODE", "disabled")
    os.environ.setdefault("WANDB_SILENT", "true")


@pytest.fixture
def released_layout(tmp_path):
    """Synthetic data in the released layout, cell line K562; returns the task dir."""
    raw = _helpers._make_h5ad(
        tmp_path / "raw.h5ad", _helpers._go_genes(12), cell_line="K562"
    )
    dm = PertDataModule(
        datasource="generic",
        data_paths=[raw],
        train_cell_types=["K562"],
        test_cell_type="K562",
        hvg_number=20,
        min_cells=10,
        min_de_genes=3,
        target_sum=4000,
        obsm_key="raw",
        xtraining_strategy="train_together_implicit",
        cache_dir=str(tmp_path / "generic_cache"),
    )
    dm.prepare_data()
    dm.setup("fit")
    task = tmp_path / "public" / TASK
    (task / "splits").mkdir(parents=True)
    ad.read_h5ad(f"{dm.cache_path}/combined.h5ad").write_h5ad(
        task / "de_adata_test.h5ad"
    )
    with open(task / "splits" / "train_test_split.pkl", "wb") as f:
        pickle.dump(dm.condition_group, f)
    with open(task / "splits" / "subgroup.pkl", "wb") as f:
        pickle.dump(dm.subgroup, f)
    return task


def _dm(task: Path, tmp_path: Path, **kw) -> PertDataModule:
    args = dict(
        datasource="preprocessed",
        data_paths=[str(task / "de_adata_test.h5ad")],
        split_path=str(task / "splits"),
        train_cell_types=["K562"],
        test_cell_type="K562",
        xtraining_strategy="train_together_implicit",
        obsm_key="raw",
        batch_size=8,
        cache_dir=str(tmp_path / "cache"),
    )
    args.update(kw)
    return PertDataModule(**args)


def test_preprocessed_test_stage_without_fit(released_layout, tmp_path):
    """Checkpoint evaluation sets up only the test stage; splits must still resolve."""
    dm = _dm(released_layout, tmp_path)
    dm.prepare_data()
    dm.setup("test")
    assert len(dm.test_data) > 0
    assert set(dm.test_adata.obs["condition"]) <= set(dm.condition_group["test"])
    # Fixed GEARS vocabulary (what the released checkpoints' embeddings index).
    assert len(dm.pert2id) == len(_get_id2pert()) + 1


def test_preprocessed_uses_shipped_de(released_layout, tmp_path):
    path = released_layout / "de_adata_test.h5ad"
    dm = _dm(released_layout, tmp_path)
    dm.prepare_data()
    dm.setup("test")  # no DE in the file yet: computed and cached
    assert DE_UNS_KEY in dm.adata.uns
    assert glob.glob(f"{dm.cache_path}/de_adata_test*.h5ad")

    shipped = ad.read_h5ad(path)
    shipped.uns.update(dm.adata.uns)
    shipped.write_h5ad(path)
    dm2 = _dm(released_layout, tmp_path, cache_dir=str(tmp_path / "cache2"))
    dm2.prepare_data()
    dm2.setup("test")
    assert not glob.glob(
        f"{dm2.cache_path}/de_adata_test*.h5ad"
    ), "shipped DE is used as is"


def test_split_path_file_equals_directory(released_layout, tmp_path):
    import joblib

    groups = joblib.load(released_layout / "splits" / "train_test_split.pkl")
    sub = joblib.load(released_layout / "splits" / "subgroup.pkl")
    joblib.dump((groups, sub), tmp_path / "split.joblib")
    a = _dm(released_layout, tmp_path, split_path=str(tmp_path / "split.joblib"))
    b = _dm(released_layout, tmp_path)
    for dm in (a, b):
        dm.prepare_data()
        dm.setup("test")
    assert a.condition_group == b.condition_group
    assert a.test_adata.obs_names.equals(b.test_adata.obs_names)


@pytest.mark.parametrize(
    "kw, msg",
    [
        ({"split_path": None}, "requires split_path"),
        ({"data_paths": ["a.h5ad", "b.h5ad"]}, "exactly one h5ad"),
        ({"train_cell_types": "all"}, "explicit train_cell_types"),
        ({"datasource": "nope"}, "datasource must be one of"),
    ],
)
def test_preprocessed_validation(released_layout, tmp_path, kw, msg):
    with pytest.raises(ValueError, match=msg):
        _dm(released_layout, tmp_path, **kw)


def _compose(name: str, overrides: list[str]):
    with initialize_config_dir(version_base="1.3", config_dir=str(REPO / "configs")):
        return compose(config_name=name, overrides=overrides)


@pytest.mark.parametrize(
    "name",
    sorted(
        Path(p).stem for p in glob.glob(str(REPO / "configs/pretrained/K562_*.yaml"))
    ),
)
def test_pretrained_configs_resolve_into_public_data_dir(name, tmp_path):
    cfg = OmegaConf.to_container(_compose(f"pretrained/{name}", []), resolve=True)
    root = str(tmp_path / "public")
    assert cfg["download_public_data"] is True
    assert cfg["datamodule"]["datasource"] == "preprocessed"
    assert cfg["datamodule"]["data_paths"][0].startswith(root)
    assert cfg["datamodule"]["split_path"].startswith(root)
    if cfg["mode"] != "baseline":
        assert cfg["checkpoint_path"] == f"{root}/checkpoints/{name}.ckpt"


def test_pretrained_flow_train_test_predict(released_layout, tmp_path, monkeypatch):
    """Train with a pretrained config, then evaluate/predict from the checkpoint only."""
    monkeypatch.chdir(REPO)
    common = [
        "download_public_data=false",
        f"++datamodule.cache_dir={tmp_path / 'cache'}",
        "datamodule.batch_size=128",
        f"++graph.cache_dir={tmp_path}",
        "graph.graph_cfg.graph1.graph_type=go_top_50",
        # The GNN runs over the full GEARS vocabulary (~10k nodes) per batch; keep it
        # tiny so this plumbing test is fast on CPU (CI).
        "model.pert_model.num_layers=1",
        "model.pert_model.hidden_dim=8",
        "model.pert_model.num_heads=1",
    ]
    ckpt_dir = tmp_path / "ckpt"
    metrics = train(
        _compose(
            "pretrained/K562_unseen_pert_gat",
            common
            + [
                "mode=train",
                "training.epochs=2",
                f"+training.checkpoint={{dirpath: {ckpt_dir}, save_last: true, save_top_k: 0}}",
            ],
        )
    )
    assert "test_pearson_delta" in metrics
    ckpt = ckpt_dir / "last.ckpt"
    assert ckpt.exists()

    tested = train(
        _compose(
            "pretrained/K562_unseen_pert_gat", common + [f"checkpoint_path={ckpt}"]
        )
    )
    assert tested["test_pearson_delta"] == pytest.approx(
        metrics["test_pearson_delta"], abs=1e-5
    )

    out = tmp_path / "pred"
    train(
        _compose(
            "pretrained/K562_unseen_pert_gat",
            common + ["mode=predict", f"checkpoint_path={ckpt}", f"save_dir={out}"],
        )
    )
    with open(out / "test_results.pkl", "rb") as f:
        results = pickle.load(f)
    pred = ad.read_h5ad(out / "test_predictions.h5ad")
    truth = ad.read_h5ad(out / "test_ground_truth.h5ad")
    ctrl = ad.read_h5ad(out / "test_controls.h5ad")
    assert pred.shape == truth.shape == ctrl.shape == results["output"].shape
    assert (
        pred.n_obs > 0 and not pred.obs["control"].any() and ctrl.obs["control"].all()
    )


def test_pretrained_baseline_config(released_layout, tmp_path, monkeypatch):
    monkeypatch.chdir(REPO)
    metrics = train(
        _compose(
            "pretrained/K562_unseen_pert_baseline",
            [
                "download_public_data=false",
                f"++datamodule.cache_dir={tmp_path / 'cache'}",
            ],
        )
    )
    assert "test_pearson_delta" in metrics


# --- Zenodo download -------------------------------------------------------------


def _zip_bytes(folder: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(f"{folder}/file.txt", folder)
    return buf.getvalue()


class _FakeResponse:
    def __init__(self, payload: bytes):
        self.payload = payload
        self.headers = {"content-length": str(len(payload))}

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size):
        yield self.payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _fake_record(tmp_path, corrupt: str | None = None):
    payloads = {
        name: _zip_bytes(folder) for name, folder in public_data.ARCHIVES.items()
    }
    files = {
        name: {
            "key": name,
            "links": {"self": f"https://example.invalid/{name}"},
            "checksum": "md5:"
            + hashlib.md5(b"x" if name == corrupt else data).hexdigest(),
        }
        for name, data in payloads.items()
    }
    by_url = {f["links"]["self"]: payloads[n] for n, f in files.items()}
    return files, by_url


def test_ensure_public_data_downloads_and_extracts(tmp_path, monkeypatch):
    import requests

    files, by_url = _fake_record(tmp_path)
    monkeypatch.setattr(public_data, "_record_files", lambda record_id: files)
    monkeypatch.setattr(requests, "get", lambda url, **kw: _FakeResponse(by_url[url]))
    dest = public_data.ensure_public_data(tmp_path / "pub")
    for folder in public_data.ARCHIVES.values():
        assert (dest / folder / "file.txt").read_text() == folder
    assert not list(dest.glob(".extract_*")) and not list(dest.glob("*.part"))

    # Everything present: no network at all.
    def _no_network(*a, **k):
        raise AssertionError("network used although data is present")

    monkeypatch.setattr(public_data, "_record_files", _no_network)
    assert public_data.ensure_public_data(tmp_path / "pub") == dest


def test_ensure_public_data_rejects_bad_checksum(tmp_path, monkeypatch):
    import requests

    files, by_url = _fake_record(tmp_path, corrupt="checkpoints.zip")
    monkeypatch.setattr(public_data, "_record_files", lambda record_id: files)
    monkeypatch.setattr(requests, "get", lambda url, **kw: _FakeResponse(by_url[url]))
    with pytest.raises(IOError, match="md5 mismatch"):
        public_data.ensure_public_data(tmp_path / "pub")
    assert not (tmp_path / "pub" / "checkpoints.zip").exists()
    assert not (tmp_path / "pub" / "checkpoints.zip.part").exists()


def test_preprocessed_accepts_dense_x(released_layout, tmp_path):
    path = released_layout / "de_adata_test.h5ad"
    a = ad.read_h5ad(path)
    a.X = a.X.toarray()
    a.write_h5ad(path)
    dm = _dm(released_layout, tmp_path)
    dm.prepare_data()
    dm.setup("test")
    assert len(dm.test_data) > 0


def test_graph_root_prefers_base_path_over_the_repo_copy(tmp_path):
    """The base path wins when it holds the graph; the repo copy is the fallback.

    STRING ships in the repo's data/graphs/, so pointing GSP_BASE_PATH at a
    directory without it must not make the graph disappear -- but a copy under
    the base path must still take precedence, which is how a user substitutes
    their own.
    """
    import pandas as pd

    from gspp.data.graphmodule import GSPGraph

    g = GSPGraph.__new__(GSPGraph)
    g.cache_dir = str(tmp_path)

    # Nothing under the base path: fall back to the shipped copy.
    shipped = g._load_network_df("string")
    assert shipped is not None and len(shipped) > 0

    # A copy under the base path takes precedence.
    own = tmp_path / "graphs" / "string" / "v11.5.parquet"
    own.parent.mkdir(parents=True)
    pd.DataFrame({"source": ["A"], "target": ["B"], "weight": [1.0]}).to_parquet(own)
    assert len(g._load_network_df("string")) == 1


def test_subgroup_skips_dropped_perturbations():
    from collections import defaultdict

    from gspp.metrics import log_metrics

    logged = {}

    class _LM:
        def log(self, key, value):
            logged[key] = value

    metrics_pert = defaultdict(lambda: defaultdict(list))
    metrics_pert["A+ctrl"]["pearson_delta"] = 0.5
    log_metrics(
        {"pearson_delta": 0.5},
        metrics_pert,
        cs.TEST,
        {"test_subgroup": {"unseen_single": ["A+ctrl", "DROPPED+ctrl"]}},
        _LM(),
    )
    assert logged["test_unseen_single_pearson_delta"] == 0.5


def test_ensure_public_data_concurrent_first_use(tmp_path, monkeypatch):
    import threading

    import requests

    files, by_url = _fake_record(tmp_path)
    calls = []

    def _get(url, **kw):
        calls.append(url)
        return _FakeResponse(by_url[url])

    monkeypatch.setattr(public_data, "_record_files", lambda record_id: files)
    monkeypatch.setattr(requests, "get", _get)
    errors = []

    def _run():
        try:
            public_data.ensure_public_data(tmp_path / "pub")
        except Exception as e:  # pragma: no cover - surfaced below
            errors.append(e)

    threads = [threading.Thread(target=_run) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(calls) == len(public_data.ARCHIVES)  # each archive downloaded once
    for folder in public_data.ARCHIVES.values():
        assert (tmp_path / "pub" / folder / "file.txt").read_text() == folder
