"""
model.py — XGBoost ranking model (binary classification proxy for CTR)
"""

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from xgboost import XGBClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.calibration import CalibratedClassifierCV

MODEL_PATH = Path(__file__).parent / "artifacts" / "ranker.joblib"


# training

def train_ranker(X: pd.DataFrame, y: np.ndarray,
                 user_ids: np.ndarray) -> XGBClassifier:
    """
    Train an XGBoost binary classifier as a CTR ranker.
    Uses GroupShuffleSplit so that no user leaks between train & val.
    """
    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    tr_idx, val_idx = next(gss.split(X, y, groups=user_ids))

    X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
    y_tr, y_val = y[tr_idx],     y[val_idx]

    scale_pos = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)

    model = XGBClassifier(
        n_estimators       = 400,
        max_depth          = 6,
        learning_rate      = 0.05,
        subsample          = 0.8,
        colsample_bytree   = 0.8,
        scale_pos_weight   = scale_pos,
        eval_metric        = "auc",
        early_stopping_rounds = 30,
        random_state       = 42,
        n_jobs             = -1,
        verbosity          = 1,
    )
    model.fit(
        X_tr, y_tr,
        eval_set           = [(X_val, y_val)],
        verbose            = 50,
    )
    print(f"Best iteration: {model.best_iteration}  |  "
          f"Val AUC: {model.best_score:.4f}")
    return model


def save_model(model, path: Path = MODEL_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    print(f"Model saved → {path}")


def load_model(path: Path = MODEL_PATH):
    return joblib.load(path)


# scoring

def predict_scores(model, X: pd.DataFrame) -> np.ndarray:
    """Return P(click) for each row in X."""
    return model.predict_proba(X)[:, 1]


def rank_items_for_user(model, X: pd.DataFrame,
                         item_ids: np.ndarray,
                         top_k: int = 10) -> np.ndarray:
    """Return top-K item IDs ranked by predicted CTR."""
    scores = predict_scores(model, X)
    top_k  = min(top_k, len(scores))
    order  = np.argsort(scores)[::-1][:top_k]
    return item_ids[order], scores[order]
