import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def ratings():
    rng = np.random.default_rng(0)
    rows = []
    for u in range(1, 21):
        n = int(rng.integers(8, 30))
        items = rng.choice(200, size=n, replace=False)
        ts = np.sort(rng.integers(0, 50, size=n)) * 1000 + u  # includes ties
        for m, t in zip(items, ts):
            rows.append((u, int(m), float(rng.integers(1, 11)) / 2, int(t)))
    return pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])
