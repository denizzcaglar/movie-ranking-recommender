"""
feature_engineering.py — user & item feature construction for learning-to-rank
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder


# item feats
GENRE_COLS = [
    "Action", "Adventure", "Animation", "Children", "Comedy", "Crime",
    "Documentary", "Drama", "Fantasy", "Horror", "Musical", "Mystery",
    "Romance", "Sci-Fi", "Thriller", "War", "Western",
]


def build_item_features(movies: pd.DataFrame,
                         ratings_train: pd.DataFrame) -> pd.DataFrame:
    """
    For each item (movieId) compute:
      • genre one-hot (17 dims)
      • global avg rating, rating count, rating std
      • release year (parsed from title)
    """
    # genre one hot
    genre_dummies = movies["genres"].str.get_dummies(sep="|")
    for g in GENRE_COLS:
        if g not in genre_dummies:
            genre_dummies[g] = 0
    genre_dummies = genre_dummies[GENRE_COLS]
    genre_dummies.index = movies["movieId"].values

    #  global rating stats 
    item_stats = (ratings_train.groupby("movieId")["rating"]
                  .agg(item_mean_rating="mean",
                       item_rating_count="count",
                       item_rating_std="std")
                  .fillna(0))

    # release year
    movies = movies.copy()
    movies["year"] = (movies["title"]
                      .str.extract(r"\((\d{4})\)$")
                      .astype(float)
                      .fillna(2000))

    item_feats = (movies.set_index("movieId")[["year"]]
                  .join(genre_dummies)
                  .join(item_stats))
    item_feats["item_rating_count"] = np.log1p(item_feats["item_rating_count"])
    return item_feats.fillna(0)


# user feats

def build_user_features(ratings_train: pd.DataFrame) -> pd.DataFrame:
    """
    For each user compute:
      • mean / std / count of their ratings
      • genre affinity vector (avg rating per genre, from interaction history)
      • recency: days since last rating (normalised)
    """
    user_stats = (ratings_train.groupby("userId")["rating"]
                  .agg(user_mean_rating="mean",
                       user_rating_count="count",
                       user_rating_std="std")
                  .fillna(0))
    user_stats["user_rating_count"] = np.log1p(user_stats["user_rating_count"])

    # recency
    max_ts = ratings_train["timestamp"].max()
    user_recency = (ratings_train.groupby("userId")["timestamp"]
                    .max()
                    .rename("last_ts"))
    user_recency = ((max_ts - user_recency) / 86_400).rename("days_since_last")

    user_feats = user_stats.join(user_recency)
    return user_feats.fillna(0)


def build_pair_features(df: pd.DataFrame,
                         user_feats: pd.DataFrame,
                         item_feats: pd.DataFrame) -> pd.DataFrame:
    """
    For each (user, item) pair merge user & item features and add:
      • interaction: user_mean_rating × item_mean_rating
      • novelty: 1 / log2(item_rating_count + 2)   (long-tail bonus)
    Returns X (feature matrix) and y (binary: rating ≥ 4 → clicked).
    """
    df = df.copy()
    df = df.join(user_feats, on="userId").join(item_feats, on="movieId")

    df["cross_mean"] = df["user_mean_rating"] * df["item_mean_rating"]
    df["novelty"]    = 1.0 / np.log2(df["item_rating_count"] + 2)

    feature_cols = (
        list(user_feats.columns)
        + list(item_feats.columns)
        + ["cross_mean", "novelty"]
    )
    X = df[feature_cols].astype(np.float32)
    y = (df["rating"] >= 4.0).astype(np.int32)
    return X, y, df["userId"].values


def build_candidate_pairs(user_ids: np.ndarray,
                           ratings_train: pd.DataFrame,
                           item_feats: pd.DataFrame,
                           n_candidates: int = 50,
                           seed: int = 42) -> pd.DataFrame:
    """
    For online inference: for each user sample N unseen items as candidates.
    Returns a DataFrame ready for feature construction.
    """
    rng    = np.random.default_rng(seed)
    all_items = item_feats.index.values
    rows   = []
    seen   = ratings_train.groupby("userId")["movieId"].apply(set).to_dict()

    for uid in user_ids:
        unseen = np.setdiff1d(all_items, list(seen.get(uid, set())))
        chosen = rng.choice(unseen, size=min(n_candidates, len(unseen)), replace=False)
        rows.extend({"userId": uid, "movieId": iid, "rating": np.nan,
                     "timestamp": 0} for iid in chosen)
    return pd.DataFrame(rows)
