"""
inference.py — low-latency serving with Redis cache
Caches top-K recommendations per user so repeated requests are O(1).
"""

import json
import time
import numpy as np
import pandas as pd
from typing import Optional

try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False

from model import load_model, rank_items_for_user
from feature_engineering import (
    build_user_features, build_item_features,
    build_pair_features, build_candidate_pairs,
)


# ── Redis client

class RecommendationCache:
    """Thin wrapper around Redis for recommendation caching."""

    TTL_SECONDS = 3_600   # 1 hour

    def __init__(self, host: str = "localhost", port: int = 6379, db: int = 0):
        if not REDIS_AVAILABLE:
            raise ImportError("Install redis-py: pip install redis")
        self._r = redis.Redis(host=host, port=port, db=db,
                               decode_responses=True)

    def _key(self, user_id: int, top_k: int) -> str:
        return f"recs:u{user_id}:k{top_k}"

    def get(self, user_id: int, top_k: int) -> Optional[list[dict]]:
        raw = self._r.get(self._key(user_id, top_k))
        return json.loads(raw) if raw else None

    def set(self, user_id: int, top_k: int, recs: list[dict]) -> None:
        self._r.setex(self._key(user_id, top_k),
                      self.TTL_SECONDS, json.dumps(recs))

    def invalidate(self, user_id: int) -> None:
        """Call after a new interaction is recorded for this user."""
        for k in (5, 10, 20, 50):
            self._r.delete(self._key(user_id, k))

    def ping(self) -> bool:
        try:
            return self._r.ping()
        except Exception:
            return False


# recommender

class Recommender:
    """
    Online recommender that:
      1. Checks Redis cache → returns instantly if hit.
      2. Builds feature vectors for unseen candidates.
      3. Scores with XGBoost → returns top-K.
      4. Writes result to Redis.
    """

    def __init__(self, ratings_train: pd.DataFrame,
                 user_feats: pd.DataFrame,
                 item_feats: pd.DataFrame,
                 movies: pd.DataFrame,
                 model=None,
                 use_cache: bool = True,
                 redis_host: str = "localhost"):
        self.ratings_train = ratings_train
        self.user_feats    = user_feats
        self.item_feats    = item_feats
        self.movies        = movies.set_index("movieId")
        self.model         = model or load_model()
        self.cache         = (RecommendationCache(host=redis_host)
                              if use_cache and REDIS_AVAILABLE else None)
        print(f"Recommender ready | cache={'✓' if self.cache else '✗'}")

    def recommend(self, user_id: int, top_k: int = 10) -> list[dict]:
        t0 = time.perf_counter()

        # cache hit
        if self.cache:
            cached = self.cache.get(user_id, top_k)
            if cached is not None:
                latency = (time.perf_counter() - t0) * 1000
                print(f"[cache hit]  user={user_id}  latency={latency:.1f} ms")
                return cached

        # build candidates & features
        cands = build_candidate_pairs(
            np.array([user_id]), self.ratings_train,
            self.item_feats, n_candidates=200
        )
        if cands.empty:
            return []

        X_cands, _, _ = build_pair_features(
            cands, self.user_feats, self.item_feats
        )
        item_ids = cands["movieId"].values

        # rank
        ranked_ids, ranked_scores = rank_items_for_user(
            self.model, X_cands, item_ids, top_k=top_k
        )

        # format
        recs = []
        for rank, (iid, score) in enumerate(zip(ranked_ids, ranked_scores), 1):
            title = (self.movies.loc[iid, "title"]
                     if iid in self.movies.index else f"item_{iid}")
            recs.append({"rank": rank, "movieId": int(iid),
                          "title": title, "score": float(score)})

        # cache write
        if self.cache:
            self.cache.set(user_id, top_k, recs)

        latency = (time.perf_counter() - t0) * 1000
        print(f"[cache miss] user={user_id}  latency={latency:.1f} ms")
        return recs
