import pandas as pd

from mores.data.split import global_cutoff_split, leave_last_n_split


def _keys(df):
    return set(zip(df.userId, df.movieId))


def test_leave_last_n_no_overlap_and_temporal(ratings):
    train, test = leave_last_n_split(ratings, n=3, min_train=2)
    assert len(train) + len(test) == len(ratings)
    assert not (_keys(train) & _keys(test))
    max_train = train.groupby("userId").timestamp.max()
    min_test = test.groupby("userId").timestamp.min()
    assert (min_test > max_train.reindex(min_test.index)).all()
    assert (test.groupby("userId").size() >= 3).all()


def test_leave_last_n_ties_go_to_test():
    df = pd.DataFrame({"userId": [1] * 6, "movieId": range(6), "rating": 4.0,
                       "timestamp": [1, 2, 3, 4, 4, 5]})
    train, test = leave_last_n_split(df, n=2, min_train=1)
    assert sorted(test.movieId) == [3, 4, 5]
    assert sorted(train.movieId) == [0, 1, 2]


def test_leave_last_n_small_user_kept_in_train():
    df = pd.DataFrame({"userId": [1, 1, 1], "movieId": [1, 2, 3], "rating": 4.0,
                       "timestamp": [1, 2, 3]})
    train, test = leave_last_n_split(df, n=2, min_train=5)
    assert len(test) == 0 and len(train) == 3


def test_global_cutoff_temporal(ratings):
    train, test = global_cutoff_split(ratings, test_frac=0.3)
    assert len(test) > 0
    assert test.timestamp.min() > train.timestamp.max()
    assert not (_keys(train) & _keys(test))
    assert set(test.userId) <= set(train.userId)
    assert set(test.movieId) <= set(train.movieId)
