"""
Released TxPert data and checkpoints (Zenodo record 15420279).

The record holds the preprocessed K562 datasets used in the paper, their GEARS
splits and the released model checkpoints::

    <PUBLIC_DATA_DIR>/
        checkpoints/K562_unseen_{pert_gat,pert_exphormer,pert_exphormer_mg,cell_gat}.ckpt
        K562_single_cell_line/{de_adata_test.h5ad, splits/{train_test_split,subgroup}.pkl}
        K562_cross_cell_lines/{de_adata_test.h5ad, splits/{train_test_split,subgroup}.pkl}

``ensure_public_data`` downloads (md5-verified) and extracts whatever is missing;
once everything is present it does not touch the network. Configs reference
these files with the ``${public_data:<relative path>}`` resolver.
"""

from __future__ import annotations

import hashlib
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Dict, Optional, Union

from filelock import FileLock
from loguru import logger
from omegaconf import OmegaConf

import gspp.constants as cs

ZENODO_RECORD_ID = "15420279"

# archive name -> top-level directory it extracts to
ARCHIVES: Dict[str, str] = {
    "checkpoints.zip": "checkpoints",
    "K562_single_cell_line.zip": "K562_single_cell_line",
    "K562_cross_cell_lines.zip": "K562_cross_cell_lines",
}


def public_data_path(relative: str = "") -> str:
    """Absolute path of ``relative`` inside the public data directory."""
    return str(Path(cs.PUBLIC_DATA_DIR) / relative)


OmegaConf.register_new_resolver("public_data", public_data_path, replace=True)


def ensure_public_data(
    dest: Optional[Union[str, Path]] = None, record_id: str = ZENODO_RECORD_ID
) -> Path:
    """
    Make sure the released data and checkpoints are available under ``dest``.

    Args:
        dest: Target directory (default ``cs.PUBLIC_DATA_DIR``).
        record_id: Zenodo record to download from.

    Returns:
        Path: The directory holding the extracted data.
    """
    dest = Path(dest if dest is not None else cs.PUBLIC_DATA_DIR)
    if not _missing(dest):
        return dest

    dest.mkdir(parents=True, exist_ok=True)
    # Serialize concurrent first-use runs sharing dest; re-check once the lock is held.
    with FileLock(str(dest / ".download.lock")):
        missing = _missing(dest)
        if not missing:
            return dest
        logger.info(f"Fetching released TxPert data into {dest}: {missing}")
        record_files = _record_files(record_id)
        for name in missing:
            archive = dest / name
            if not archive.exists():
                if name not in record_files:
                    raise FileNotFoundError(f"{name} not in Zenodo record {record_id}")
                _download(record_files[name], archive)
            _extract(archive, dest)
    return dest


def _missing(dest: Path) -> list:
    return [name for name, folder in ARCHIVES.items() if not (dest / folder).is_dir()]


def _record_files(record_id: str) -> Dict[str, dict]:
    import requests

    response = requests.get(f"https://zenodo.org/api/records/{record_id}", timeout=60)
    response.raise_for_status()
    return {f["key"]: f for f in response.json().get("files", [])}


def _download(file_info: dict, target: Path) -> None:
    """Stream a record file to ``target``, verifying its md5 before moving it in place."""
    import requests
    from tqdm import tqdm

    url = file_info["links"]["self"]
    partial = target.with_name(target.name + ".part")
    md5 = hashlib.md5()
    logger.info(f"Downloading {url} -> {target}")
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        with (
            open(partial, "wb") as f,
            tqdm(total=total, unit="B", unit_scale=True, desc=target.name) as progress,
        ):
            for chunk in response.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                md5.update(chunk)
                progress.update(len(chunk))

    expected = file_info.get("checksum", "")
    if expected.startswith("md5:") and expected[4:] != md5.hexdigest():
        partial.unlink()
        raise IOError(
            f"md5 mismatch for {target.name}: got {md5.hexdigest()}, expected {expected[4:]}"
        )
    partial.rename(target)


def _extract(archive: Path, dest: Path) -> None:
    """Extract into a temporary directory first so an interrupted run leaves no partial folder."""
    with tempfile.TemporaryDirectory(dir=dest, prefix=".extract_") as tmp:
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(tmp)
        for entry in Path(tmp).iterdir():
            target = dest / entry.name
            if target.exists():
                shutil.rmtree(target) if target.is_dir() else target.unlink()
            entry.rename(target)
    logger.info(f"Extracted {archive.name}")
