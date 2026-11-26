"""Full-catalog top-K offline evaluation.

For each test user with at least one relevant test item (rating >= threshold),
every catalog item not in the user's train history is scored, the top-K are
taken and compared against the relevant test items.

Run: ``python -m mores.eval.offline``
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import svds

from mores.eval import metrics as M


class Popularity:
    name = "Popularity"

    def fit(self, X: sp.csr_matrix):
        self.pop = np.asarray((X > 0).sum(axis=0)).ravel().astype(float)
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return np.tile(self.pop, (len(users), 1))


class PureSVD:
    """Truncated SVD of the user x item rating matrix (missing = 0)."""

    def __init__(self, k: int = 50, seed: int = 42):
        self.k, self.seed = k, seed
        self.name = f"PureSVD(k={k})"

    def fit(self, X: sp.csr_matrix):
        rng = np.random.default_rng(self.seed)
        v0 = rng.standard_normal(min(X.shape))
        u, s, vt = svds(X.astype(float), k=self.k, v0=v0)
        self.user_vecs = u * s
        self.item_vecs = vt.T
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return self.user_vecs[users] @ self.item_vecs.T


class ItemKNN:
    """Item-item cosine similarity on binary interactions, top-k neighbours kept."""

    def __init__(self, k: int = 100):
        self.k = k
        self.name = f"ItemKNN(k={k})"

    def fit(self, X: sp.csr_matrix):
        B = (X > 0).astype(float).tocsc()
        norms = np.sqrt(np.asarray(B.multiply(B).sum(axis=0)).ravel())
        norms[norms == 0] = 1.0
        Bn = B @ sp.diags(1.0 / norms)
        S = (Bn.T @ Bn).toarray()
        np.fill_diagonal(S, 0.0)
        if self.k < S.shape[0]:
            drop = np.argpartition(-S, self.k, axis=0)[self.k:]
            np.put_along_axis(S, drop, 0.0, axis=0)
        self.S = S
        self.B = B.tocsr()
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return np.asarray(self.B[users] @ self.S)


def build_matrix(train: pd.DataFrame):
    users = np.sort(train["userId"].unique())
    items = np.sort(train["movieId"].unique())
    uidx = {u: i for i, u in enumerate(users)}
    iidx = {m: i for i, m in enumerate(items)}
    X = sp.csr_matrix(
        (train["rating"].to_numpy(float), (train["userId"].map(uidx), train["movieId"].map(iidx))),
        shape=(len(users), len(items)),
    )
    return X, uidx, iidx


def evaluate(models, train: pd.DataFrame, test: pd.DataFrame, k: int = 10,
             threshold: float = 4.0, batch: int = 256) -> pd.DataFrame:
    X, uidx, iidx = build_matrix(train)
    rel = test[(test["rating"] >= threshold) & test["userId"].isin(uidx) & test["movieId"].isin(iidx)]
    relevant = {uidx[u]: {iidx[m] for m in g} for u, g in rel.groupby("userId")["movieId"]}
    eval_users = np.array(sorted(relevant), dtype=int)
    kk = min(k, X.shape[1] - 1)
    rows = []
    for model in models:
        model.fit(X)
        all_recs, scores = [], {"Recall": [], "NDCG": [], "MRR": [], "MAP": []}
        for start in range(0, len(eval_users), batch):
            ub = eval_users[start:start + batch]
            S = np.array(model.score(ub), dtype=float)
            S[X[ub].nonzero()] = -np.inf  # exclude train history
            top = np.argpartition(-S, kk, axis=1)[:, :k]
            order = np.argsort(-np.take_along_axis(S, top, axis=1), axis=1, kind="stable")
            top = np.take_along_axis(top, order, axis=1)
            for u, recs, srow in zip(ub, top, S):
                recs = [i for i in recs.tolist() if np.isfinite(srow[i])]
                r = relevant[u]
                all_recs.append(recs)
                scores["Recall"].append(M.recall_at_k(recs, r, k))
                scores["NDCG"].append(M.ndcg_at_k(recs, r, k))
                scores["MRR"].append(M.mrr_at_k(recs, r, k))
                scores["MAP"].append(M.average_precision_at_k(recs, r, k))
        row = {"model": model.name}
        row.update({f"{n}@{k}": float(np.mean(v)) if v else 0.0 for n, v in scores.items()})
        row[f"Coverage@{k}"] = M.catalog_coverage(all_recs, X.shape[1], k)
        row["users"] = len(eval_users)
        rows.append(row)
    return pd.DataFrame(rows)


def default_models():
    return [Popularity(), ItemKNN(100), PureSVD(50)]


def main() -> None:
    from mores.data.download import load_ratings
    from mores.data.split import global_cutoff_split, leave_last_n_split

    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--n", type=int, default=10, help="leave-last-N per user")
    p.add_argument("--data-dir", default="data")
    a = p.parse_args()
    ratings = load_ratings(a.data_dir)
    splits = {
        f"leave-last-{a.n}": leave_last_n_split(ratings, n=a.n),
        "global-cutoff-80/20": global_cutoff_split(ratings, test_frac=0.2),
    }
    for name, (train, test) in splits.items():
        print(f"\n## Split: {name} (train={len(train)}, test={len(test)})")
        print(evaluate(default_models(), train, test, k=a.k).to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
