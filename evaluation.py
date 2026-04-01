"""
evaluation.py — NDCG@K and MAP evaluation for the ranking model
"""

import numpy as np
import pandas as pd
from typing import Optional


# core metrics

def dcg_at_k(relevances: np.ndarray, k: int) -> float:
    relevances = np.asarray(relevances[:k], dtype=float)
    if relevances.size == 0:
        return 0.0
    positions = np.arange(1, relevances.size + 1)
    return float(np.sum(relevances / np.log2(positions + 1)))


def ndcg_at_k(relevances: np.ndarray, k: int) -> float:
    ideal = dcg_at_k(np.sort(relevances)[::-1], k)
    if ideal == 0:
        return 0.0
    return dcg_at_k(relevances, k) / ideal


def average_precision(relevances: np.ndarray) -> float:
    hits, total, ap = 0, 0, 0.0
    for i, r in enumerate(relevances, 1):
        if r > 0:
            hits += 1
            ap   += hits / i
        total += 1
    return ap / max(hits, 1)


#  per user eval

def evaluate_ranking(model,
                      test_df: pd.DataFrame,
                      X_test: pd.DataFrame,
                      k_values: list[int] = (5, 10, 20)) -> dict:
    """
    For each user in test_df, score their test items and compute NDCG@K / MAP.

    Parameters
    ----------
    model    : trained XGBClassifier
    test_df  : raw test rows (userId, movieId, rating)
    X_test   : aligned feature matrix for test_df
    k_values : list of K cutoffs

    Returns
    -------
    dict of metric → mean across users
    """
    from model import predict_scores   # to avoid circular

    scores = predict_scores(model, X_test)
    test_df = test_df.copy()
    test_df["score"]     = scores
    test_df["relevance"] = (test_df["rating"] >= 4.0).astype(int)

    results = {f"NDCG@{k}": [] for k in k_values}
    results["MAP"] = []

    for uid, group in test_df.groupby("userId"):
        group = group.sort_values("score", ascending=False)
        rels  = group["relevance"].values

        for k in k_values:
            results[f"NDCG@{k}"].append(ndcg_at_k(rels, k))
        results["MAP"].append(average_precision(rels))

    return {metric: float(np.mean(vals)) for metric, vals in results.items()}


def print_metrics(metrics: dict) -> None:
    print("\n── Ranking Evaluation ────────────────────────────────")
    for metric, val in metrics.items():
        print(f"  {metric:<12}  {val:.4f}")
    print("──────────────────────────────────────────────────────\n")
