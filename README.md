# 🎬 MoReS
### Movie Recommendation System using SVD and Knowledge Graphs

> A hybrid recommendation engine benchmarking recommendation models across collaborative filtering, gradient boosting, and knowledge graph approaches on the MovieLens dataset.

---

## Overview

MoReS (Movie Recommendation System) is a comprehensive benchmarking framework for recommendation algorithms. It evaluates models from simple popularity baselines through SVD matrix factorization to Knowledge Graph Convolutional Networks, measuring performance across both accuracy and ranking metrics.

---

## Models Benchmarked

| # | Model | Type |
|---|-------|------|
| 1 | Popularity Baseline | Non-personalised |
| 2 | KNN (User-based, Cosine) | Collaborative Filtering |
| 3 | KNN (Item-based) | Collaborative Filtering |
| 4 | SVD | Matrix Factorisation |
| 5 | LightGBM | Gradient Boosting |
| 6 | KGCN (experimental, conceptual prototype only) | Knowledge Graph |

---

## Results

### SVD (Best Accuracy Model)
| Metric | Score |
|--------|-------|
| NDCG@10 | **0.851** |
| MRR | **0.875** |
| RMSE | **0.848** |
| ILD (Diversity) | 0.723 |

### Knowledge Graph Convolutional Network
| Metric | Score |
|--------|-------|
| MAE | **0.643** |
| NDCG@10 | 0.765 |
| Metadata types used | 5 |

*These numbers come from the original notebook (random split, ranking over each user's held-out ratings) and will be replaced once the temporal full-catalog evaluation below is run.*

The corrected protocol lives in `src/mores`:

- **Split** (`mores.data.split`): temporal, either per-user leave-last-N or a global
  timestamp cutoff; every test rating is later than the corresponding train ratings.
- **Features** (`mores.data.features`): computed from the train window only.
- **Evaluation** (`mores.eval.offline`): for each test user, score every item not in
  their train history, take the top-K and compare with their relevant test items
  (rating >= 4). Reports Recall@K, NDCG@K, MRR, MAP@K and catalog coverage.
- **Baselines**: popularity, item-KNN (cosine), and PureSVD (truncated SVD via scipy).

```bash
pip install -e ".[dev]"
python -m mores.eval.offline        # downloads MovieLens latest-small once into data/
pytest -q
```

KGCN is an experimental prototype and is not part of the evaluated set.

---

## Dataset

[MovieLens Latest Small](https://grouplens.org/datasets/movielens/latest/) — auto-downloaded at runtime.

- ~100,000 ratings
- ~9,000 movies
- ~600 users

---

## Installation

```bash
git clone https://github.com/wavykid04/MoReS.git
cd MoReS
pip install -r requirements.txt
```

### Requirements
```
numpy<2
scikit-surprise
pandas
lightgbm
matplotlib
seaborn
requests
```

---

## Usage

Open `MoReS.ipynb` in Jupyter or Google Colab and run cells top to bottom. The dataset downloads automatically.

```python
# The notebook handles:
# 1. Dataset download and preprocessing
# 2. EDA (correlation matrix, pairplots, histograms, boxplots)
# 3. Training the models
# 4. Evaluation on NDCG@10, MRR, MAE, RMSE, ILD
# 5. Comparative summary table
```

---

## Evaluation Metrics

| Metric | Type | What it measures |
|--------|------|-----------------|
| NDCG@10 | Ranking | Ranked relevance in top-10 |
| MRR | Ranking | Mean reciprocal rank of first relevant item |
| RMSE | Accuracy | Root mean squared rating error |
| MAE | Accuracy | Mean absolute rating error |
| ILD | Diversity | Intra-list diversity of recommendations |

---

## Project Structure

```
MoReS/
├── MoReS.ipynb             # Main benchmarking notebook
├── requirements.txt
├── README.md
└── ml-latest-small/        # Auto-downloaded at runtime
    ├── movies.csv
    ├── ratings.csv
    └── tags.csv
```

---

## Author
**Pragna Das** · B.E. Civil Engineering, BITS Pilani (2027)  
`F20230252@pilani.bits-pilani.ac.in`
