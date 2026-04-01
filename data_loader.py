"""
data_loader.py — MovieLens 20M dataset loader & sampler
Downloads a small subset automatically if the full dataset is absent.
"""

import os
import zipfile
import requests
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

#  consts
DATA_DIR = Path(__file__).parent / "data"
ML_SMALL_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
ML_SMALL_ZIP = DATA_DIR / "ml-latest-small.zip"
ML_SMALL_DIR = DATA_DIR / "ml-latest-small"


# helpers 
def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(url, stream=True, timeout=60)
    resp.raise_for_status()
    total = int(resp.headers.get("content-length", 0))
    with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True,
                                      desc=dest.name) as bar:
        for chunk in resp.iter_content(chunk_size=8192):
            f.write(chunk)
            bar.update(len(chunk))


def _ensure_data() -> Path:
    if ML_SMALL_DIR.exists():
        return ML_SMALL_DIR
    print("Downloading MovieLens-small (~1 MB)…")
    _download(ML_SMALL_URL, ML_SMALL_ZIP)
    with zipfile.ZipFile(ML_SMALL_ZIP, "r") as z:
        z.extractall(DATA_DIR)
    ML_SMALL_ZIP.unlink(missing_ok=True)
    print("Done.")
    return ML_SMALL_DIR

def load_movielens(n_users: int = 2_000, n_items: int = 1_000,
                   min_ratings: int = 5, seed: int = 42) -> dict[str, pd.DataFrame]:
    """
    Returns a dict with:
      ratings  — (userId, movieId, rating, timestamp)
      movies   — (movieId, title, genres)
    Subsampled to `n_users` active users and `n_items` popular items.
    """
    data_dir = _ensure_data()

    ratings = pd.read_csv(data_dir / "ratings.csv",
                          dtype={"userId": np.int32, "movieId": np.int32,
                                 "rating": np.float32, "timestamp": np.int64})
    movies  = pd.read_csv(data_dir / "movies.csv")

    rng = np.random.default_rng(seed)

    # keep most rated items
    item_counts = ratings["movieId"].value_counts()
    top_items   = item_counts.head(n_items).index
    ratings     = ratings[ratings["movieId"].isin(top_items)]

    # keep users with ≥ min_ratings after item filter
    user_counts   = ratings["userId"].value_counts()
    active_users  = user_counts[user_counts >= min_ratings].index
    sampled_users = rng.choice(active_users, size=min(n_users, len(active_users)),
                               replace=False)
    ratings = ratings[ratings["userId"].isin(sampled_users)].copy()
    movies  = movies[movies["movieId"].isin(ratings["movieId"].unique())].copy()

    # re-index
    uid_map = {v: i for i, v in enumerate(sorted(ratings["userId"].unique()))}
    iid_map = {v: i for i, v in enumerate(sorted(ratings["movieId"].unique()))}
    ratings["userId"]  = ratings["userId"].map(uid_map)
    ratings["movieId"] = ratings["movieId"].map(iid_map)
    movies["movieId"]  = movies["movieId"].map(iid_map)
    movies = movies.dropna(subset=["movieId"])
    movies["movieId"] = movies["movieId"].astype(int)

    print(f"Loaded  {ratings['userId'].nunique():,} users | "
          f"{ratings['movieId'].nunique():,} items | "
          f"{len(ratings):,} interactions")
    return {"ratings": ratings, "movies": movies}


def train_test_split_temporal(ratings: pd.DataFrame,
                               test_ratio: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Leave-last-N-out split (temporal): last test_ratio interactions per user → test."""
    ratings = ratings.sort_values(["userId", "timestamp"])
    test_idx = (ratings.groupby("userId")["timestamp"]
                .rank(pct=True, ascending=True) > (1 - test_ratio))
    return ratings[~test_idx].reset_index(drop=True), ratings[test_idx].reset_index(drop=True)
