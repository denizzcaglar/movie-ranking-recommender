"""
api.py — FastAPI REST endpoint for the ranking system
Run: uvicorn api:app --reload --port 8000
"""

import time
import pickle
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from data_loader import load_movielens, train_test_split_temporal
from feature_engineering import build_user_features, build_item_features
from model import load_model
from inference import Recommender


# ── app state ─────────────────────────────────────────────────────────────────

_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model & data once at startup."""
    print("Loading data & model…")
    data   = load_movielens()
    train, _ = train_test_split_temporal(data["ratings"])
    uf     = build_user_features(train)
    itf    = build_item_features(data["movies"], train)
    model  = load_model()

    _state["recommender"] = Recommender(
        ratings_train = train,
        user_feats    = uf,
        item_feats    = itf,
        movies        = data["movies"],
        model         = model,
        use_cache     = True,        # set False if no Redis
    )
    print("Ready!")
    yield
    _state.clear()


app = FastAPI(
    title       = "Movie Ranking API",
    description = "Personalised movie recommendations via XGBoost CTR model",
    version     = "1.0.0",
    lifespan    = lifespan,
)


# schemas

class RecommendationItem(BaseModel):
    rank:    int
    movieId: int
    title:   str
    score:   float = Field(..., description="Predicted CTR probability")


class RecommendationResponse(BaseModel):
    user_id:   int
    top_k:     int
    latency_ms: float
    items:     list[RecommendationItem]


#  routes 

@app.get("/health")
def health():
    return {"status": "ok", "timestamp": time.time()}


@app.get(
    "/recommend/{user_id}",
    response_model = RecommendationResponse,
    summary        = "Get top-K movie recommendations for a user",
)
def recommend(
    user_id: int,
    top_k:   int = Query(10, ge=1, le=100, description="Number of recommendations"),
):
    rec: Recommender = _state.get("recommender")
    if rec is None:
        raise HTTPException(503, "Service not ready")

    t0   = time.perf_counter()
    recs = rec.recommend(user_id, top_k=top_k)
    if not recs:
        raise HTTPException(404, f"No recommendations found for user {user_id}")

    latency = (time.perf_counter() - t0) * 1000
    return RecommendationResponse(
        user_id    = user_id,
        top_k      = top_k,
        latency_ms = round(latency, 2),
        items      = [RecommendationItem(**r) for r in recs],
    )


@app.post("/invalidate/{user_id}", summary="Bust cache for a user after new interaction")
def invalidate_cache(user_id: int):
    rec: Recommender = _state.get("recommender")
    if rec and rec.cache:
        rec.cache.invalidate(user_id)
    return {"invalidated": user_id}
