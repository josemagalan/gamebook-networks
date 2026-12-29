"""Step 8. Null models by type of book, the trend with year in detail, and robustness checks (Sections 5.1 to 5.4)."""
import random

import numpy as np
import pandas as pd
from scipy import stats

import _path  # noqa: F401
from gamebooks.data import RESULTS, SEED, Networks, corpus, load_books, load_collections, read_table, save
from gamebooks.measures import expected_visits
from gamebooks.network import contract, nodes_in_loops, prune
from gamebooks.null_models import TREES
from gamebooks.stats import benjamini_hochberg, cliff_delta, compare

books = load_books()
main, others = corpus(books)
networks = Networks(books)
A = read_table(RESULTS / "measures_A.csv").set_index("book")
year, author = books.year, books.author
relation = books.collection.map(load_collections().relation)
series = [b for b in others if relation[b] == "original series" and year[b] <= 1998]      # original run of the series
period = pd.cut(year[main], [1975, 1983, 1986, 1990, 1996], labels=["1976-1983", "1984-1986", "1987-1990", "1991-1996"])

# 1. random networks by type of book, period and author
replicates = {b: np.load(RESULTS / "null_replicates" / f"{b}_A.npz") for b in main}
subsets = {"all": main, "without reconvergence": [b for b in main if A.reconverging_options[b] == 0],
           "with reconvergence": [b for b in main if A.reconverging_options[b] > 0]}
subsets |= {p: list(period.index[period == p]) for p in period.cat.categories}
subsets |= {a: [b for b in main if author[b] == a] for a, n in author[main].value_counts().items() if n >= 4}
rows = []
for name, some in subsets.items():
    for model in (*TREES, "distance", "strict"):
        for m in ("decisions_per_reading", "depth_first_ending", "depth_mean", "depth_sd", "ending_evenness"):
            values = np.array([replicates[b][f"{model}|{m}"] for b in some])
            null, observed = values.mean(0), A.loc[some, m]
            p = (1 + (np.abs(null - null.mean()) >= abs(observed.mean() - null.mean()) - 1e-12).sum()) / (values.shape[1] + 1)
            rows.append(dict(books=name, n=len(some), model=model, measure=m, observed=observed.mean(), expected=null.mean(), p=p,
                             books_above=int((observed.values > values.mean(1)).sum())))
save(pd.DataFrame(rows), "null_models_subsets.csv", index=False)

# 2. shape of the trend of decisions with year: straight line, step, or decline that stops
def least_squares(X, y):
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    return len(y) * np.log(((y - X @ b) ** 2).mean()), b


YEARS = range(1980, 1996)
rows = []
for name, some in (("main", main), ("other titles", series), ("all", main + series)):
    x, y = year[some].values.astype(float), np.log(A.decisions[some].values.astype(float))
    one = np.ones(len(x))
    shapes = {"line": lambda c: (np.c_[one, x], 3), "step": lambda c: (np.c_[one, x >= c], 4),
              "decline then level": lambda c: (np.c_[one, np.minimum(x, c)], 4), "line and step": lambda c: (np.c_[one, x, x >= c], 5)}
    for shape, design in shapes.items():
        fits = {c: least_squares(design(c)[0], y) for c in (YEARS if shape != "line" else [0])}
        best = min(fits, key=lambda c: fits[c][0])
        row = dict(books=name, n=len(x), shape=shape, aic=fits[best][0] + 2 * design(best)[1], year=best or np.nan)
        if shape != "step":
            row["change_per_year"] = np.exp(fits[best][1][1]) - 1
        if shape == "decline then level":
            rng, years = np.random.default_rng(SEED), []
            for _ in range(1000):
                i = rng.integers(0, len(x), len(x))
                years.append(min(YEARS, key=lambda c: least_squares(np.c_[one, np.minimum(x[i], c)], y[i])[0]))
            row["year_low"], row["year_high"] = np.percentile(years, [2.5, 97.5])
        rows.append(row)
save(pd.DataFrame(rows), "trend_shape.csv", index=False)

# 3. the trend inside each author, and the author after a curved trend
def within_author(some, m, permutations=9999):
    """Correlation of ranks after removing the mean of each author; the years are permuted within author."""
    some = [b for b in some if (author[some] == author[b]).sum() >= 2]
    g = author[some]
    x, y = (pd.Series(stats.rankdata(v[some]), some) for v in (year, A[m]))
    x, y = ((v - v.groupby(g).transform("mean")).values for v in (x, y))
    size = np.sqrt((x @ x) * (y @ y))
    rng, where = np.random.default_rng(SEED), [np.flatnonzero(g.values == a) for a in g.unique()]
    r, count = x @ y / size, 0
    for _ in range(permutations):
        z = y.copy()
        for i in where:
            z[i] = y[rng.permutation(i)]
        count += abs(x @ z / size) >= abs(r) - 1e-12
    return dict(n=len(some), authors=g.nunique(), rho=r, p=(1 + count) / (permutations + 1))


rows = []
for name, some in (("main", main), ("all", main + series)):
    for m in ("decisions", "endings", "pages", "pages_per_reading", "reconverging_options"):
        rows.append(dict(books=name, author="all authors, within author", measure=m, **within_author(some, m)))
        for a in ("Edward Packard", "R. A. Montgomery"):
            mine = [b for b in some if author[b] == a]
            rho, p = stats.spearmanr(year[mine], A.loc[mine, m])
            rows.append(dict(books=name, author=a, measure=m, n=len(mine), authors=1, rho=rho, p=p))
save(pd.DataFrame(rows), "trend_within_author.csv", index=False)

per_author = author[main].value_counts()
selected = [b for b in main if per_author[author[b]] >= 4]
table = pd.read_csv(RESULTS / "year_author.csv").set_index("measure")
n, k = len(selected), author[selected].nunique()
rows = []
for m in table.index:
    y, x = stats.rankdata(A.loc[selected, m]), stats.rankdata(year[selected])
    x = (x - x.mean()) / x.std()
    curved = np.c_[np.ones(n), x, x ** 2]
    full = np.c_[curved, pd.get_dummies(author[selected]).values.astype(float)[:, 1:]]
    r0, r1 = (((y - X @ np.linalg.lstsq(X, y, rcond=None)[0]) ** 2).sum() for X in (curved, full))
    r2 = table.partial_r2_author[m]
    rows.append(dict(measure=m, partial_r2=r2, adjusted=1 - (1 - r2) * (n - 2) / (n - k - 1),
                     F=(r2 / (k - 1)) / ((1 - r2) / (n - k - 1)), partial_r2_curved_year=(r0 - r1) / r0))
save(pd.DataFrame(rows), "author_effect.csv", index=False)
two = [[b for b in main if author[b] == a] for a in ("Edward Packard", "R. A. Montgomery")]
rows = [dict(measure=m, median_packard=A.loc[two[0], m].median(), median_montgomery=A.loc[two[1], m].median(),
             delta=cliff_delta(A.loc[two[0], m], A.loc[two[1], m]), p=stats.mannwhitneyu(A.loc[two[0], m], A.loc[two[1], m]).pvalue) for m in table.index]
t = pd.DataFrame(rows)
t["q"] = benjamini_hochberg(t.p)
save(t, "packard_montgomery.csv", index=False)

# 4. how often a page asks for a decision, and how many readings it takes to see the book
def readings_needed(net, start, rng, simulated=4000):
    """Share of pages seen in one random reading, and random readings after which half and 80% of the pages have been seen on average."""
    if nodes_in_loops(net):
        seen = dict.fromkeys(net, 0)
        for _ in range(simulated):
            u, visited = start, {start}
            for _ in range(3000):
                if not net[u]:
                    break
                u = rng.choice(net[u])
                visited.add(u)
            for u in visited:
                seen[u] += 1
        p = np.array([seen[u] / simulated for u in net])
    else:
        visits, _ = expected_visits(net, start)
        p = np.array([visits[u] for u in net])
    p = p.clip(0, 1)

    def needed(share):
        """Infinite if 5,000 readings are not enough, so that the book still counts as above the rest in the comparison."""
        return next((k for k in range(1, 5000) if (1 - (1 - p) ** k).mean() >= share), np.inf)

    return dict(seen_in_one=p.mean(), readings_half=needed(.5), readings_80=needed(.8))


def pages_per_choice(net, start):
    """Expected page visits in a random reading, per visit to a page with more than one exit. Both counts come from the page network."""
    visits, trapped = expected_visits(net, start)
    choices = sum(visits[u] for u in net if len(net[u]) > 1)
    return sum(visits[u] for u in net) / choices if choices and trapped < 1e-9 else np.nan


R = pd.DataFrame({b: readings_needed(*networks.get(b), random.Random(b)) for b in main + others}).T
R["decision_page_share"] = A.decision_pages / A.pages
R["pages_per_choice_in_reading"] = pd.Series({b: pages_per_choice(*networks.get(b)) for b in main + others})
R["options_to_shared_pages"], R["reconverging_options"] = A.options_to_shared_pages, A.reconverging_options
save(R.join(books.collection), "reading_effort.csv", index_label="book")
t = R.loc[main].groupby(period, observed=True).agg(["median", "min", "max"])
t.columns = ["_".join(c) for c in t.columns]
t.insert(0, "books", period.value_counts())
save(t, "reading_effort_by_period.csv", index_label="period")
rows = [dict(measure=c, median_main=R.loc[main, c].median(), median_others=R.loc[others, c].median(), delta=cliff_delta(R.loc[main, c], R.loc[others, c]),
             rho_year=stats.spearmanr(year[main], R.loc[main, c]).statistic) for c in R]
save(pd.DataFrame(rows), "reading_effort_summary.csv", index=False)

# 5. robustness of the comparison with other collections
rows = []
for missing in (0, 7, 15, 20, 30, 40):                  # % of the true endings that every network of the other collections would lack
    t = A.loc[main + others, ["endings"]].astype(float)
    t.loc[main, "endings"] *= 100 - missing            # same order as others / (1 - missing), with exact ties
    t.loc[others, "endings"] *= 100
    rows.append(dict(missing=missing / 100, **compare(t, ["endings"], main, others, books.collection)[["delta", "ci_low", "ci_high"]].iloc[0]))
save(pd.DataFrame(rows), "missing_endings.csv", index=False)
size = books.collection[others].value_counts()
median = A.loc[others].groupby(books.collection[others])[["endings", "decisions", "reconverging_options"]].median()[size.sort_index() >= 4]
save(pd.DataFrame([dict(measure=m, collections=len(median), main=A.loc[main, m].median(), below_main=int((median[m] < A.loc[main, m].median()).sum()),
                        above_main=int((median[m] > A.loc[main, m].median()).sum())) for m in median]), "collections_against_main.csv", index=False)

# pages whose only exit leads to a lower-numbered page are often a way of failing: what is left of the loops, in the decision
# network, if they are endings
rows = []
for b in main + others:
    if A.share_in_loops[b] <= .3 or A.decisions[b] == 0:
        continue
    net, start = networks.get(b)
    cut = prune({u: [] if len(v) == 1 and v[0] < u else v for u, v in net.items()}, start)
    dec, _ = contract(cut, start)
    rows.append(dict(book=b, collection=books.collection[b], share_in_loops=A.share_in_loops[b], failures_as_endings=nodes_in_loops(dec) / len(dec)))
save(pd.DataFrame(rows), "loops_as_endings.csv", index=False)
