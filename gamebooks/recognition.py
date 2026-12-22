"""Cross-validation, balanced accuracy and its intervals."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline

from .data import SEED
from .features import Prepare


def folds(X, y, repeat, authors=None):
    """The same five outer folds in every step. With authors, all the books of an author fall in the same fold."""
    if authors is not None:
        return list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED + repeat).split(X, y, authors))
    return list(StratifiedKFold(5, shuffle=True, random_state=SEED + repeat).split(X, y))


def forest(trees, seed):
    return make_pipeline(Prepare(), RandomForestClassifier(trees, class_weight="balanced_subsample", min_samples_leaf=2, random_state=seed, n_jobs=1))


def out_of_sample(model, X, y, repeat, authors=None):
    """Series predicted for each book by a model that has not seen it."""
    predicted = np.empty_like(y)
    for train, test in folds(X, y, repeat, authors):
        predicted[test] = model.fit(X[train], y[train]).predict(X[test])
    return predicted


def balanced(hits, y):
    """Mean of the per-class hit rates; hits holds the hit rate of each book."""
    return np.mean([hits[y == c].mean() for c in np.unique(y)])


def interval(hits, y, n=1000):
    """95% interval from resampling the books of each class."""
    rng = np.random.default_rng(SEED)
    groups = [np.where(y == c)[0] for c in np.unique(y)]
    return np.percentile([np.mean([hits[rng.choice(g, len(g))].mean() for g in groups]) for _ in range(n)], [2.5, 97.5])


def summary(hits, y):
    low, high = interval(hits, y)
    return dict(balanced_accuracy=balanced(hits, y), ci_low=low, ci_high=high)
