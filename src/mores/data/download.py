"""Download MovieLens latest-small once and cache it locally."""
from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
DEFAULT_DIR = Path("data")
DATASET_NAME = "ml-latest-small"


def download_movielens(data_dir: str | Path = DEFAULT_DIR, force: bool = False) -> Path:
    """Return the extracted dataset directory, downloading only if missing."""
    data_dir = Path(data_dir)
    target = data_dir / DATASET_NAME
    if (target / "ratings.csv").exists() and not force:
        return target
    data_dir.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URL, timeout=60) as resp:
        payload = resp.read()
    (data_dir / f"{DATASET_NAME}.sha256").write_text(hashlib.sha256(payload).hexdigest())
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        zf.extractall(data_dir)
    return target


def load_ratings(data_dir: str | Path = DEFAULT_DIR) -> pd.DataFrame:
    return pd.read_csv(download_movielens(data_dir) / "ratings.csv")


def load_movies(data_dir: str | Path = DEFAULT_DIR) -> pd.DataFrame:
    return pd.read_csv(download_movielens(data_dir) / "movies.csv")
