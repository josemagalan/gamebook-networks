"""Step 9. Recognition of collections by a random forest with fixed parameters (Section 5.2, Table 7 and Figure 5)."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import _path  # noqa: F401
from gamebooks.data import load_collections, save
from gamebooks.features import ENDINGS, SHAPE, SIZE, feature_table, recognition_sample
from gamebooks.recognition import balanced, forest, interval, out_of_sample, summary

REPEATS = 20
SETS = {
    "year": ["year"], "pages": ["pages"], "decisions and endings": ["decisions", "endings"], "types of ending": ENDINGS,
    "shape": SHAPE, "size": SIZE, "size and shape": SIZE + SHAPE, "size, shape and types of ending": SIZE + SHAPE + ENDINGS,
    "year and size": ["year"] + SIZE, "year, size, shape and types of ending": ["year"] + SIZE + SHAPE + ENDINGS,
}


def predictions(sample, columns):
    X, y = sample[columns].values.astype(float), sample.collection.values.astype(object)
    return Parallel(-1)(delayed(out_of_sample)(forest(400, i), X, y, i) for i in range(REPEATS))


features = feature_table()
rows, hits = [], {}
problems = {"18 collections": (recognition_sample(features), list(SETS)),
            "8 largest collections": (recognition_sample(features, 15), ["size", "size and shape"]),
            "26 collections, structure only": (recognition_sample(features, structure_only=True), ["size and shape"])}
for problem, (sample, sets) in problems.items():
    y = sample.collection.values.astype(object)
    for s in sets:
        predicted = predictions(sample, SETS[s])
        h = hits[problem, s] = np.mean([p == y for p in predicted], 0)
        rows.append(dict(problem=problem, books=len(y), collections=len(set(y)), features=s, **summary(h, y)))
    if problem == "18 collections":
        by_book = pd.DataFrame({s: hits[problem, s] for s in sets}, index=sample.index)
        by_book.insert(0, "collection", y)
        save(by_book, "recognition_books.csv", index_label="book")
    if problem == "8 largest collections":
        gain = hits[problem, "size and shape"] - hits[problem, "size"]
        low, high = interval(gain, y)
        rows.append(dict(problem=problem, books=len(y), collections=len(set(y)), features="gain from shape",
                         balanced_accuracy=balanced(gain, y), ci_low=low, ci_high=high))
    if problem.startswith("26"):                 # any collection of the same series counts as correct
        series = load_collections().series
        same = np.mean([[series[a] == series[b] for a, b in zip(p, y)] for p in predicted], 0)
        rows.append(dict(problem=problem, books=len(y), collections=len(set(y)), features="size and shape, same series correct", **summary(same, y)))
save(pd.DataFrame(rows), "recognition.csv", index=False)
