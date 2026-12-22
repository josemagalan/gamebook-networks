"""Step 11. Ten families of models with nested cross-validation (Section 5.5, Figure 4b and Table S10).

Five outer folds repeated five times; the parameters are chosen with three inner folds, only within the training books,
and so are the medians and percentiles used to fill and clip the features.

Usage: python analysis/11_models.py [--choice-only]
"""
import os
import warnings

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
os.environ["PYTHONWARNINGS"] = "ignore"
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import _path  # noqa: F401
from _scenario import CHOICE_ONLY, FOLDER, keep
from gamebooks.data import save
from gamebooks.features import ENDINGS, SHAPE, SIZE, Prepare, feature_table, recognition_sample
from gamebooks.recognition import balanced, folds, interval, summary

REPEATS = 5


def models(seed, classes):
    """Each family with its grid of parameters."""
    equal = np.ones(classes) / classes
    trees = {"min_samples_leaf": [1, 2, 4], "max_features": ["sqrt", .5]}

    def scaled(m):
        return Pipeline([("scale", StandardScaler()), ("model", m)])

    return {
        "Extremely randomised trees": (ExtraTreesClassifier(300, class_weight="balanced", random_state=seed), trees),
        "Random forest": (RandomForestClassifier(300, class_weight="balanced_subsample", random_state=seed), trees),
        "Gradient boosting": (LGBMClassifier(class_weight="balanced", learning_rate=.05, min_child_samples=5, subsample=.8, subsample_freq=1,
                                             colsample_bytree=.6, random_state=seed, n_jobs=1, verbose=-1),
                              {"n_estimators": [100, 250], "num_leaves": [4, 15]}),
        "Linear discriminant": (scaled(LinearDiscriminantAnalysis(solver="lsqr", priors=equal)), {"model__shrinkage": [.05, .2, .5]}),
        "Naive Bayes": (scaled(GaussianNB(priors=equal)), {"model__var_smoothing": [1e-3, 1e-2, 1e-1]}),
        "Logistic regression": (scaled(LogisticRegression(class_weight="balanced", max_iter=2000)), {"model__C": [.05, .5, 5]}),
        "Support vectors (radial)": (scaled(SVC(class_weight="balanced")), {"model__C": [1, 10, 100], "model__gamma": ["scale", .01]}),
        "Neural network": (scaled(MLPClassifier((50,), max_iter=600, random_state=seed)), {"model__alpha": [.1, 1, 10]}),
        "Decision tree": (DecisionTreeClassifier(class_weight="balanced", random_state=seed), {"max_depth": [6, 10, None], "min_samples_leaf": [1, 3]}),
        "Nearest neighbours": (scaled(KNeighborsClassifier(weights="distance")), {"model__n_neighbors": [1, 3, 5, 9]}),
    }


def fit_fold(name, X, y, repeat, fold):
    train, test = folds(X, y, repeat)[fold]
    model, grid = models(repeat, y.max() + 1)[name]
    model, grid = Pipeline([("prepare", Prepare()), ("fit", model)]), {f"fit__{k}": v for k, v in grid.items()}
    search = GridSearchCV(model, grid, scoring="balanced_accuracy", cv=StratifiedKFold(3, shuffle=True, random_state=repeat), n_jobs=1)
    return test, search.fit(X[train], y[train]).predict(X[test]) == y[test]


def run(sample, sets, name):
    _, y = np.unique(sample.label.values.astype(str), return_inverse=True)
    rows, hits = [], {}
    for s, columns in sets.items():
        X = sample[columns].values.astype(float)
        for m in models(0, y.max() + 1):
            h = np.zeros(len(y))
            for test, ok in Parallel(-1)(delayed(fit_fold)(m, X, y, i, j) for i in range(REPEATS) for j in range(5)):
                h[test] += ok / REPEATS
            hits[m, s] = h
            rows.append(dict(model=m, features=s, books=len(y), series=y.max() + 1, **summary(h, y)))
            print(name, "|", s, "|", m, round(rows[-1]["balanced_accuracy"], 3), flush=True)
    save(pd.DataFrame(rows), f"{FOLDER}models_{name}.csv", index=False)
    rows = []
    for m in models(0, y.max() + 1):
        for gain, more, less in (("shape", "size and shape", "size"), ("types of ending", "size, shape and types of ending", "size and shape")):
            if more in sets:
                d = hits[m, more] - hits[m, less]
                low, high = interval(d, y)
                rows.append(dict(model=m, gain_from=gain, difference=balanced(d, y), ci_low=low, ci_high=high))
    save(pd.DataFrame(rows), f"{FOLDER}models_gains_{name}.csv", index=False)


features = feature_table("A", keep, prepared=False)
sets = {"size": SIZE, "size and shape": SIZE + SHAPE, "size, shape and types of ending": SIZE + SHAPE + ENDINGS}
if not CHOICE_ONLY:
    sets["year, size, shape and types of ending"] = ["year"] + SIZE + SHAPE + ENDINGS
run(recognition_sample(features), sets, "with_endings")
run(recognition_sample(features, structure_only=True), {"size": SIZE, "size and shape": SIZE + SHAPE}, "structure_only")
