import pandas as pd

from mores.data.features import item_features, user_features
from mores.data.split import leave_last_n_split


def test_user_features_values():
    train = pd.DataFrame({"userId": [1, 1, 2], "movieId": [1, 2, 1],
                          "rating": [4.0, 2.0, 5.0], "timestamp": [10, 20, 5]})
    f = user_features(train)
    assert f.loc[1, "mean_rating"] == 3.0
    assert f.loc[1, "num_ratings"] == 2
    assert f.loc[1, "last_ts"] == 20
    assert f.loc[2, "mean_rating"] == 5.0
    assert item_features(train).loc[1, "item_num_ratings"] == 2


def test_features_use_train_window_only(ratings):
    train, test = leave_last_n_split(ratings, n=3, min_train=2)
    f = user_features(train)
    first_test = test.groupby("userId").timestamp.min().reindex(f.index)
    assert (f["last_ts"] < first_test.fillna(float("inf"))).all()
    assert f["num_ratings"].sum() == len(train)
    # Features computed on the train split differ from full-data (leaky) features.
    full = user_features(ratings)
    assert (full["num_ratings"] > f["num_ratings"].reindex(full.index)).any()
