# 🎬 Personalized Movie Ranking & Recommendation System

A production style learning-to-rank pipeline that predicts click-through probability (CTR) for movie recommendations using XGBoost, evaluated with NDCG@K and MAP on the MovieLens dataset.

---

## Overview

| | |
|---|---|
| **Task** | Personalized item ranking (CTR prediction) |
| **Model** | XGBoost binary classifier (rating ≥ 4 → click proxy) |
| **Dataset** | MovieLens-small (~100K ratings, auto-downloaded) |
| **Evaluation** | NDCG@5 / @10 / @20, MAP |
| **Serving** | FastAPI REST API + Redis cache |

---

## Results

| Metric | Score |
|---|---|
| NDCG@5 | 0.7563 |
| NDCG@10 | 0.8497 |
| MAP | 0.7560 |
| Val AUC | 0.6159 |

---

## Architecture

```
MovieLens Dataset (auto-downloaded)
        │
        ▼
Feature Engineering
  ├── User features   → mean/std rating, activity count, recency
  ├── Item features   → genre one-hot (17 dims), popularity, release year
  └── Pair features   → cross signals, novelty score
        │
        ▼
XGBoost Ranker
  └── GroupShuffleSplit (no user leakage between train/val)
        │
        ├──► Offline Evaluation (NDCG@K, MAP)
        │
        └──► Online Serving
               ├── Redis cache (TTL 1h, invalidated on new interaction)
               └── FastAPI  GET /recommend/{user_id}
```

---

## Project Structure

```
movie-ranking-recommender/
├── train.py                 # Entry point — run this first
├── data_loader.py           # Auto-downloads MovieLens, temporal split
├── feature_engineering.py   # User / item / pair feature construction
├── model.py                 # XGBoost training & persistence
├── evaluation.py            # NDCG@K and MAP implementation
├── inference.py             # Redis cache layer + online scorer
├── api.py                   # FastAPI REST server
└── requirements.txt
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train  (MovieLens-small ~1 MB is downloaded automatically)
python train.py

# 3. Serve the API
uvicorn api:app --reload --port 8000
```

### API Usage

```bash
# Get top-10 recommendations for user 42
curl http://localhost:8000/recommend/42?top_k=10

# Bust cache after a new interaction
curl -X POST http://localhost:8000/invalidate/42
```

**Example response:**
```json
{
  "user_id": 42,
  "top_k": 10,
  "latency_ms": 3.2,
  "items": [
    { "rank": 1, "movieId": 318, "title": "Shawshank Redemption (1994)", "score": 0.934 },
    { "rank": 2, "movieId": 858, "title": "Godfather, The (1972)",       "score": 0.921 }
  ]
}
```

---

## Feature Engineering

### User Features
| Feature | Description |
|---|---|
| `user_mean_rating` | Average rating given by this user |
| `user_rating_std` | Rating variance (taste consistency) |
| `user_rating_count` | log(1 + # ratings) |
| `days_since_last` | Recency signal |

### Item Features
| Feature | Description |
|---|---|
| `genre_*` (17 dims) | One-hot genre encoding |
| `item_mean_rating` | Global average rating |
| `item_rating_count` | log(1 + # ratings) — popularity |
| `year` | Release year |

### Pair Features
| Feature | Description |
|---|---|
| `cross_mean` | user_mean × item_mean |
| `novelty` | 1 / log₂(popularity + 2) — long-tail bonus |

---

## Key Design Decisions

**Why binary classification instead of regression?**
Rating ≥ 4 as a click proxy is a simpler and more robust training signal than raw rating prediction. It directly optimises for what we care about: will the user engage?

**Why GroupShuffleSplit?**
Splitting randomly would leak user history into the validation set, inflating metrics. Grouping by `userId` ensures the model is evaluated on truly unseen users.

**Why Redis cache?**
Re-scoring 200 candidates per request at every call is wasteful. Caching with a 1-hour TTL reduces p99 latency from ~50ms to <1ms on cache hits, and the cache is invalidated immediately when a user records a new interaction.

---

## Dataset

MovieLens-small (~1 MB) is downloaded automatically on first run from [GroupLens](https://grouplens.org/datasets/movielens/latest/). No manual setup required.

To use the full MovieLens 20M dataset, download it from the same link and place it in `data/ml-20m/`.

---

## Dependencies

```
xgboost       >= 2.0
scikit-learn  >= 1.3
fastapi       >= 0.110
redis         >= 5.0  (optional — caching only)
```
