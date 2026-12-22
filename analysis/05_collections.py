"""Step 5. The 90 books against the other collections (Section 5.3, Table 3 and Figure 3)."""
import numpy as np
import pandas as pd
from scipy import stats

import _path  # noqa: F401
from gamebooks.data import RESULTS, corpus, load_books, load_collections, read_table, save
from gamebooks.stats import cliff_delta, compare

MEASURES = ["endings", "decisions", "depth_mean", "decisions_per_reading", "treeness", "pages", "options_per_decision",
            "pages_per_reading", "likeliest_ending", "reconverging_options", "compactness", "stratum",
            "depth_max", "depth_first_ending", "ending_evenness", "ending_share", "share_in_loops", "median_jump",
            "compactness_decisions", "stratum_decisions", "partial_bottleneck", "pages_to_first_decision"]
CORE = ["pages", "decisions", "endings", "reconverging_options"]

books, collections = load_books(), load_collections()
main, others = corpus(books)
relation = books.collection.map(collections.relation)
col, year, own = books.collection, books.year, books.network_source == "own"
A, B = (read_table(RESULTS / f"measures_{o}.csv").set_index("book") for o in "AB")

# main comparison, with endings that stop the reading (A) or keep their way out (B), and without the 16 works beyond pure choice
save(compare(A, MEASURES, main, others, col), "collections_A.csv", index=False)
save(compare(B, MEASURES, main, others, col), "collections_B.csv", index=False)
save(compare(A, MEASURES, main, [b for b in others if not books.beyond_choice[b]], col), "collections_choice_only.csv", index=False)

# which collections are compared
subsets = {
    "all": lambda b: True,
    "networks read by us": lambda b: own[b],
    "without the 101 titles of the original series": lambda b: relation[b] != "original series",
    "without the original and sister series": lambda b: relation[b] not in ("original series", "sister series"),
    "without EE02 and EE03": lambda b: b not in ("EE02", "EE03"),
}
rows = []
for name, keep in subsets.items():
    some = [b for b in others if keep(b)]
    rows.append(compare(A, CORE, main, some, col).assign(comparison=name, works=len(some)))
for name, first, last, keep in (("same period", 1976, 1986, lambda b: True), ("same period", 1987, 1998, lambda b: True),
                                ("original series, same period", 1987, 1998, lambda b: relation[b] == "original series")):
    mine = [b for b in main if first <= year[b] <= last]
    some = [b for b in others if first <= year[b] <= last and keep(b)]
    rows.append(pd.DataFrame([dict(comparison=f"{name}, {first}-{last}", works=len(some), n_main=len(mine), measure=m,
                                   delta=cliff_delta(A.loc[mine, m], A.loc[some, m])) for m in CORE]))
save(pd.concat(rows), "collections_subsets.csv", index=False)

# compactness, stratum and treeness after adjusting for pages and decisions (regression on ranks),
# in the works with at least one decision, where the three measures exist
rows = []
t = A.loc[main + others, ["compactness", "stratum", "treeness", "pages", "decisions"]].dropna()
for m in ("compactness", "stratum", "treeness"):
    X = np.c_[np.ones(len(t)), stats.rankdata(t.pages), stats.rankdata(t.decisions)]
    y = stats.rankdata(t[m])
    residual = pd.Series(y - X @ np.linalg.lstsq(X, y, rcond=None)[0], t.index)
    is_main = t.index.isin(main)
    rows.append(dict(measure=m, delta_adjusted=cliff_delta(residual[is_main], residual[~is_main])))
save(pd.DataFrame(rows), "collections_adjusted_for_size.csv", index=False)

# medians by collection
both = main + others
medians = A.loc[both, MEASURES].groupby(col[both]).median()
medians.insert(0, "works_with_page_crossed_by_every_reading", (A.crossed_by_every_reading[both] > 0).groupby(col[both]).sum())
medians.insert(0, "books", col[both].value_counts())
medians.insert(0, "name", collections.name)
save(medians, "collections_medians.csv", index_label="collection")
