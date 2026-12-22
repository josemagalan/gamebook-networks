"""Step 12. Shapley values of the sets of measures (Section 5.5, Table S11 and Figure S3).

Exact values: the model is trained with every combination of sets and scored on books left out of training.

Usage: python analysis/12_shapley.py [--choice-only]
"""
import itertools
import math
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import _path  # noqa: F401
from _scenario import CHOICE_ONLY, FOLDER, keep
from gamebooks.data import SEED, save
from gamebooks.features import ENDINGS, SHAPE, Prepare, feature_table, recognition_sample
from gamebooks.recognition import balanced, forest, out_of_sample

REPEATS = 10
PLAYERS = {"pages": ["pages"], "decisions and endings": ["decisions", "endings"], "shape": SHAPE, "types of ending": ENDINGS, "year": ["year"]}


def build(model, seed, classes):
    if model == "Random forest":
        return forest(300, seed)
    if model == "Extremely randomised trees":
        return make_pipeline(Prepare(), ExtraTreesClassifier(300, class_weight="balanced", min_samples_leaf=2, random_state=seed, n_jobs=1))
    return make_pipeline(Prepare(), StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage=.2, priors=np.ones(classes) / classes))


def run(sample, model, games):
    """Rows for each game (a list of players), overall and by series."""
    names, y = np.unique(sample.label.values.astype(str), return_inverse=True)
    classes = len(names)
    largest = max(games.values(), key=len)
    coalitions = [c for k in range(1, len(largest) + 1) for c in itertools.combinations(largest, k)]

    def hits(coalition, repeat):
        X = sample[[f for p in coalition for f in PLAYERS[p]]].values.astype(float)
        return out_of_sample(build(model, repeat, classes), X, y, repeat) == y

    done = Parallel(-1)(delayed(hits)(c, i) for c in coalitions for i in range(REPEATS))
    value = {frozenset(c): np.mean(done[j * REPEATS:(j + 1) * REPEATS], 0) for j, c in enumerate(coalitions)}
    value[frozenset()] = np.full(len(y), 1 / classes)

    members = [np.where(y == c)[0] for c in range(classes)]
    weight = np.concatenate([np.full(len(g), 1 / len(g) / classes) for g in members])
    rng = np.random.default_rng(SEED)
    boot = [np.concatenate([rng.choice(g, len(g)) for g in members]) for _ in range(1000)]
    total, by_series = [], []
    for game, players in games.items():
        n = len(players)
        for p in players:
            rest = [q for q in players if q != p]
            phi = sum(math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n) * (value[frozenset(c + (p,))] - value[frozenset(c)])
                      for k in range(n) for c in itertools.combinations(rest, k))
            low, high = np.percentile([(phi[i] * weight).sum() for i in boot], [2.5, 97.5])
            total.append(dict(game=game, model=model, players=p, books=len(y), series=classes, shapley=balanced(phi, y), ci_low=low, ci_high=high))
            by_series += [dict(game=game, series=names[c], books=len(g), players=p, shapley=phi[g].mean()) for c, g in enumerate(members)]
    print(model, *games, flush=True)
    return total, by_series


features = feature_table("A", keep, prepared=False)
sample = recognition_sample(features)
all_players = list(PLAYERS)
no_year = all_players[:-1]
if CHOICE_ONLY:
    total, _ = run(sample, "Random forest", {"forest": no_year})
else:
    total, by_series = run(sample, "Random forest", {"forest": no_year, "forest with year": all_players})
    save(pd.DataFrame([r for r in by_series if r["game"] == "forest"]), "shapley_series.csv", index=False)
    total += run(sample, "Extremely randomised trees", {"extra trees": no_year})[0]
    total += run(sample, "Linear discriminant", {"discriminant": no_year})[0]
    total += run(recognition_sample(features, structure_only=True), "Random forest", {"forest, structure only": all_players[:3]})[0]
save(pd.DataFrame(total), FOLDER + "shapley.csv", index=False)
