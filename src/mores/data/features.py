"""User/item features computed from the training window only."""
from __future__ import annotations

import pandas as pd


def user_features(train: pd.DataFrame) -> pd.DataFrame:
    """Per-user mean rating, count and last-activity timestamp, from ``train`` only."""
    g = train.groupby("userId")
    return pd.DataFrame(
        {
            "mean_rating": g["rating"].mean(),
            "num_ratings": g["rating"].size(),
            "last_ts": g["timestamp"].max(),
        }
    )


def item_features(train: pd.DataFrame) -> pd.DataFrame:
    g = train.groupby("movieId")
    return pd.DataFrame({"item_mean_rating": g["rating"].mean(), "item_num_ratings": g["rating"].size()})
