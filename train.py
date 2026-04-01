"""
train.py — end-to-end training script for Project 1
Run: python train.py
"""

from data_loader       import load_movielens, train_test_split_temporal
from feature_engineering import (
    build_user_features, build_item_features, build_pair_features
)
from model      import train_ranker, save_model
from evaluation import evaluate_ranking, print_metrics


def main():
    # load 
    print("\n[1/5] Loading data…")
    data   = load_movielens(n_users=2_000, n_items=1_000)
    train, test = train_test_split_temporal(data["ratings"])
    print(f"  Train: {len(train):,} rows | Test: {len(test):,} rows")

    # feats
    print("\n[2/5] Building features…")
    user_feats = build_user_features(train)
    item_feats = build_item_features(data["movies"], train)

    X_train, y_train, uids_train = build_pair_features(train, user_feats, item_feats)
    X_test,  y_test,  _          = build_pair_features(test,  user_feats, item_feats)
    print(f"  Feature dim: {X_train.shape[1]}   "
          f"CTR+ ratio (train): {y_train.mean():.2%}")

    # train
    print("\n[3/5] Training XGBoost ranker…")
    model = train_ranker(X_train, y_train, uids_train)

    # evaluate
    print("\n[4/5] Evaluating…")
    metrics = evaluate_ranking(model, test, X_test, k_values=[5, 10, 20])
    print_metrics(metrics)

    # save
    print("[5/5] Saving model…")
    save_model(model)
    print("Done! ✓\n")


if __name__ == "__main__":
    main()
