"""Table of features for the groups and the recognition of collections (Section 5.5)."""
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin

from .data import DATA, RESULTS, Networks, load_books, load_collections, read_table

SIZE = ["pages", "decisions", "endings"]
SHAPE = ["options_per_decision", "ending_share", "reconverging", "in_loops", "depth_first_ending", "depth_mean", "depth_max",
         "decisions_per_reading", "likeliest_ending", "compactness", "stratum", "treeness", "partial_bottleneck",
         "pages_per_segment", "pages_to_first_decision"]
TYPES = ["death", "trapped", "failure", "return", "success", "new life", "open"]
ENDINGS = ["type_" + t for t in TYPES] + ["bad", "good"]


class Prepare(TransformerMixin, BaseEstimator):
    """Fills missing values with the median and clips each feature to its 1st and 99th percentiles, both taken from the
    training books, so that nothing about the books left out reaches the model."""

    def fit(self, X, y=None):
        self.median_ = np.nanmedian(X, 0)
        filled = np.where(np.isnan(X), self.median_, X)
        self.low_, self.high_ = np.quantile(filled, [.01, .99], axis=0)
        return self

    def transform(self, X):
        return np.clip(np.where(np.isnan(X), self.median_, X), self.low_, self.high_)


def ending_types(books, networks):
    """Shares of each type of ending among the coded endings that a reader can reach, and share of endings coded.

    coverage_reread is the share left without the endings added in later corrections, which single_reading marks. Most of the
    other endings were also coded once; the name does not mean that they were read twice.
    """
    coded = {b: g.set_index("page") for b, g in read_table(DATA / "endings.csv").groupby("book")}
    rows = {}
    for b in books:
        net, _ = networks.get(b)
        reached = [u for u in net if not net[u]]
        if b not in coded or not reached:
            continue
        g = coded[b]
        g = g[g.index.isin(reached)]
        rows[b] = {"type_" + t: (g.type == t).mean() for t in TYPES}
        rows[b] |= dict(bad=(g.valence == "bad").mean(), good=(g.valence == "good").mean(), coverage=len(g) / len(reached),
                        coverage_reread=(g.single_reading == 0).sum() / len(reached))
    return pd.DataFrame(rows).T.round(5)


def feature_table(option="A", keep=lambda book: True, prepared=True):
    """Features of the works with at least one decision, transformed.

    keep(row) selects the works. If prepared, missing values are filled and extreme values clipped with the medians and
    percentiles of the works selected, as the groups need; the recognition of series does it within each training set.
    """
    books = load_books()
    books = books[(books.corpus != "duplicate") & books.apply(keep, axis=1)]
    m = read_table(RESULTS / f"measures_{option}.csv").set_index("book").loc[books.index]
    m = m[m.decisions > 0]
    log = np.log1p
    f = pd.DataFrame(index=m.index)
    for k in SIZE:
        f[k] = log(m[k])
    f["options_per_decision"], f["ending_share"] = m.options_per_decision, m.ending_share
    f["reconverging"], f["in_loops"] = np.sqrt(m.reconverging_options), np.sqrt(m.share_in_loops)
    for k in ("depth_first_ending", "depth_mean", "depth_max"):
        f[k] = log(m[k])
    f["decisions_per_reading"], f["likeliest_ending"] = log(m.decisions_per_reading.clip(upper=60)), m.likeliest_ending
    f["compactness"], f["stratum"] = m.compactness_decisions, m.stratum_decisions
    f["treeness"], f["partial_bottleneck"] = m.treeness, m.partial_bottleneck
    f["pages_per_segment"], f["pages_to_first_decision"] = np.log(m.pages / m.decision_nodes), log(m.pages_to_first_decision)
    if prepared:
        f = f.apply(lambda s: s.fillna(s.median()).clip(s.quantile(.01), s.quantile(.99)))
    f = f.join(ending_types(f.index, Networks(load_books())))
    f["year"], f["author"], f["collection"] = books.year, books.author, books.collection
    f["series"] = f.collection.map(load_collections().series)
    f["gallery"] = books.network_source.reindex(f.index) == "gallery"
    return f


def recognition_sample(f, minimum=8, structure_only=False, by="series"):
    """Books used to recognise original series (or collections): known year, series with enough books and, unless only structure is
    used, at least 80% of the endings coded (60% without those coded in a single reading)."""
    usable = (f.coverage >= .8) & (f.coverage_reread >= .6)
    if structure_only:
        usable |= f.gallery
    f = f[usable & f.year.notna()]
    n = f[by].value_counts()
    return f[f[by].isin(n[n >= minimum].index)].assign(label=f[by])
