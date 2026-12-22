"""Step 10. Recognition of original series by a random forest with fixed parameters (Section 5.5, Table S9 and Figure S2)."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import _path  # noqa: F401
from gamebooks.data import save
from gamebooks.features import ENDINGS, SHAPE, SIZE, feature_table, recognition_sample
from gamebooks.recognition import balanced, forest, interval, out_of_sample, summary

REPEATS = 20
SETS = {
    "year": ["year"], "pages": ["pages"], "decisions and endings": ["decisions", "endings"], "types of ending": ENDINGS,
    "shape": SHAPE, "size": SIZE, "size and shape": SIZE + SHAPE, "size, shape and types of ending": SIZE + SHAPE + ENDINGS,
    "year and size": ["year"] + SIZE, "year, size, shape and types of ending": ["year"] + SIZE + SHAPE + ENDINGS,
}


def predictions(sample, columns, authors=None):
    X, y = sample[columns].values.astype(float), sample.label.values.astype(object)
    return Parallel(-1)(delayed(out_of_sample)(forest(400, i), X, y, i, authors) for i in range(REPEATS))


def several_authors(sample):
    """Series in which at least three authors have a book, so that they can be recognised in authors not seen before."""
    known = sample[sample.author.notna()]
    n = known.groupby("label").author.nunique()
    return known[known.label.isin(n[n >= 3].index)]


features = feature_table(prepared=False)
rows, hits = [], {}
by_series = recognition_sample(features)
problems = {"series": (by_series, list(SETS)),
            "largest series": (recognition_sample(features, 15), ["size", "size and shape"]),
            "series, structure only": (recognition_sample(features, structure_only=True), ["size", "size and shape"]),
            "series with several authors": (several_authors(by_series), ["size", "size and shape", "size, shape and types of ending"]),
            "series with several authors, authors apart": (several_authors(by_series), ["size", "size and shape", "size, shape and types of ending"]),
            "collections": (recognition_sample(features, by="collection"), list(SETS))}
for problem, (sample, sets) in problems.items():
    y = sample.label.values.astype(object)
    authors = sample.author.values if problem.endswith("authors apart") else None
    for s in sets:
        predicted = predictions(sample, SETS[s], authors)
        h = hits[problem, s] = np.mean([p == y for p in predicted], 0)
        between = np.std([balanced(p == y, y) for p in predicted], ddof=1)
        rows.append(dict(problem=problem, books=len(y), classes=len(set(y)), features=s, **summary(h, y), sd_between_partitions=between))
    for gain, more, less in (("gain from shape", "size and shape", "size"),
                             ("gain from types of ending", "size, shape and types of ending", "size and shape")):
        if more in sets:
            d = hits[problem, more] - hits[problem, less]
            low, high = interval(d, y)
            rows.append(dict(problem=problem, books=len(y), classes=len(set(y)), features=gain, balanced_accuracy=balanced(d, y), ci_low=low, ci_high=high))
    if problem == "series":
        by_book = pd.DataFrame({s: hits[problem, s] for s in sets}, index=sample.index)
        by_book.insert(0, "series", y)
        save(by_book, "recognition_books.csv", index_label="book")
    print(problem, len(y), len(set(y)), flush=True)
save(pd.DataFrame(rows), "recognition.csv", index=False)
