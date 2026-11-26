import math

import pandas as pd
import pytest

from mores.eval import metrics as M
from mores.eval.offline import ItemKNN, Popularity, PureSVD, evaluate

RECS = [1, 2, 3, 4, 5]
REL = {2, 5, 9}


def test_recall():
    assert M.recall_at_k(RECS, REL, 5) == pytest.approx(2 / 3)
    assert M.recall_at_k(RECS, REL, 1) == 0.0
    assert M.recall_at_k(RECS, set(), 5) == 0.0


def test_ndcg():
    dcg = 1 / math.log2(3) + 1 / math.log2(6)
    idcg = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert M.ndcg_at_k(RECS, REL, 5) == pytest.approx(dcg / idcg)
    assert M.ndcg_at_k([2, 5, 9], REL, 3) == pytest.approx(1.0)


def test_mrr():
    assert M.mrr_at_k(RECS, REL, 5) == 0.5
    assert M.mrr_at_k(RECS, {7}, 5) == 0.0


def test_map():
    # hits at rank 2 (P=1/2) and rank 5 (P=2/5), normalised by min(3, 5) = 3
    assert M.average_precision_at_k(RECS, REL, 5) == pytest.approx((0.5 + 0.4) / 3)
    assert M.average_precision_at_k([2, 5], {2, 5}, 2) == pytest.approx(1.0)


def test_coverage():
    assert M.catalog_coverage([[1, 2], [2, 3]], 10, 2) == pytest.approx(0.3)
    assert M.catalog_coverage([[1, 2], [2, 3]], 10, 1) == pytest.approx(0.2)


def test_offline_runs_and_bounded(ratings):
    train = ratings[ratings.timestamp < 30000]
    test = ratings[ratings.timestamp >= 30000]
    res = evaluate([Popularity(), ItemKNN(10), PureSVD(5)], train, test, k=5)
    assert len(res) == 3
    for col in ["Recall@5", "NDCG@5", "MRR@5", "MAP@5", "Coverage@5"]:
        assert res[col].between(0, 1).all()


def test_offline_excludes_train_history():
    train = pd.DataFrame({"userId": [1, 1, 2, 2, 3], "movieId": [10, 20, 10, 30, 10],
                          "rating": 5.0, "timestamp": 0})
    test = pd.DataFrame({"userId": [1], "movieId": [30], "rating": [5.0], "timestamp": [1]})
    res = evaluate([Popularity()], train, test, k=1)
    # 10 is most popular but already seen by user 1; the only unseen item is 30.
    assert res.loc[0, "Recall@1"] == 1.0
    assert res.loc[0, "NDCG@1"] == 1.0
