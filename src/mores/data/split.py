"""Temporal train/test splits on a ratings frame (userId, movieId, rating, timestamp)."""
from __future__ import annotations

import pandas as pd


def leave_last_n_split(
    ratings: pd.DataFrame, n: int = 5, min_train: int = 5
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per user, hold out the ratings at or after the user's n-th most recent timestamp.

    Ratings sharing the boundary timestamp all go to test, so every test
    timestamp is strictly greater than every train timestamp of that user
    (test may therefore contain more than n rows). Users left with fewer than
    ``min_train`` train ratings are kept entirely in train.
    """
    df = ratings.sort_values(["userId", "timestamp", "movieId"], kind="mergesort")
    rank_from_end = df.groupby("userId").cumcount(ascending=False)
    boundary = df["timestamp"].where(rank_from_end == n - 1)
    boundary = boundary.groupby(df["userId"]).transform("max")
    is_test = boundary.notna() & (df["timestamp"] >= boundary)
    n_train = (~is_test).groupby(df["userId"]).transform("sum")
    is_test &= n_train >= min_train
    return df[~is_test].reset_index(drop=True), df[is_test].reset_index(drop=True)


def global_cutoff_split(
    ratings: pd.DataFrame, cutoff: int | None = None, test_frac: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train = ratings strictly before ``cutoff``; test = ratings at/after it.

    If ``cutoff`` is None it is the timestamp quantile leaving ``test_frac`` of
    ratings in test. Test is restricted to users and items seen in train.
    """
    if cutoff is None:
        cutoff = int(ratings["timestamp"].quantile(1 - test_frac))
    train = ratings[ratings["timestamp"] < cutoff]
    test = ratings[ratings["timestamp"] >= cutoff]
    test = test[test["userId"].isin(train["userId"]) & test["movieId"].isin(train["movieId"])]
    return train.reset_index(drop=True), test.reset_index(drop=True)
