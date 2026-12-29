"""Step 6. Year and author within the 90 books (Section 5.4, Tables 4 and S4) and comparison with Adams et al. (Sections 5.1 and 5.4)."""
import numpy as np
import pandas as pd
from scipy import stats

import _path  # noqa: F401
from gamebooks.data import RESULTS, SEED, corpus, load_books, load_collections, read_table, save
from gamebooks.stats import benjamini_hochberg

books = load_books()
main, others = corpus(books)
A = read_table(RESULTS / "measures_A.csv").set_index("book")
year, author = books.year, books.author
per_author = author[main].value_counts()
selected = [b for b in main if per_author[author[b]] >= 4]        # seven authors, 70 books


def author_and_year(m, rng, permutations=9999):
    """Spearman's rho with year (90 books) and effect of author on ranks after year (70 books).

    The author test permutes the residuals of the model with year alone.
    """
    y = stats.rankdata(A.loc[selected, m])
    dummies = pd.get_dummies(author[selected]).values.astype(float)
    reduced = np.c_[np.ones(len(selected)), stats.rankdata(year[selected])]
    full = np.c_[reduced, dummies[:, 1:]]
    H0, H1 = reduced @ np.linalg.pinv(reduced), full @ np.linalg.pinv(full)
    fitted = H0 @ y
    residual = y - fitted

    def f_and_r2(v):
        r0, r1 = ((v - H0 @ v) ** 2).sum(0), ((v - H1 @ v) ** 2).sum(0)
        return ((r0 - r1) / (H1.trace() - H0.trace())) / (r1 / (len(selected) - H1.trace())), (r0 - r1) / r0

    f, r2 = f_and_r2(y[:, None])
    permuted, _ = f_and_r2(np.stack([fitted + residual[rng.permutation(len(selected))] for _ in range(permutations)], 1))
    rho, p = stats.spearmanr(year[main], A.loc[main, m])
    return dict(measure=m, rho_year=rho, p_year=p, partial_r2_author=r2[0],
                p_author=(1 + (permuted >= f - 1e-12).sum()) / (permutations + 1))


# two families of tests, each with its own correction: basic measures and added measures
tables = []
for family in (["pages", "decisions", "endings", "ending_share", "options_per_decision", "reconverging_options", "share_in_loops",
                "depth_first_ending", "depth_mean", "depth_max", "decisions_per_reading", "pages_per_reading", "ending_evenness",
                "likeliest_ending", "median_jump"],
               ["treeness", "compactness", "stratum", "compactness_decisions", "stratum_decisions", "partial_bottleneck",
                "pages_to_first_decision"]):
    rng = np.random.default_rng(SEED)
    t = pd.DataFrame([author_and_year(m, rng) for m in family])
    t["q_year"], t["q_author"] = benjamini_hochberg(t.p_year), benjamini_hochberg(t.p_author)
    tables.append(t)
save(pd.concat(tables), "year_author.csv", index=False)

shown = ["pages", "decisions", "endings", "pages_per_reading", "decisions_per_reading", "options_per_decision", "reconverging_options"]
medians = A.loc[selected, shown].groupby(author[selected]).median()
medians.insert(0, "books", per_author)
save(medians, "medians_by_author.csv", index_label="author")
period = pd.cut(year[main], [1975, 1983, 1986, 1990, 1996], labels=["1976-1983", "1984-1986", "1987-1990", "1991-1996"])
medians = A.loc[main, shown].groupby(period, observed=True).median()
medians.insert(0, "books", period.value_counts())
save(medians, "medians_by_period.csv", index_label="period")

# the trend in the other titles of the original series
relation = books.collection.map(load_collections().relation)
series = [b for b in others if relation[b] == "original series" and year[b] <= 1998]      # original run of the series
rows = []
for name, some in (("other titles, 1979-1998", series), ("main books and other titles, to 1998", main + series)):
    for m in ("decisions", "endings"):
        rho, p = stats.spearmanr(year[some], A.loc[some, m])
        rows.append(dict(books=name, n=len(some), measure=m, rho_year=rho, p_year=p))
save(pd.DataFrame(rows), "year_original_series.csv", index=False)

# Adams, Beckelhymer and Marr (2019): figures of their Tables 4 and 6. Pearson, as in that study
ADAMS = [("pages", 98, -.251, .188), ("endings", 20, -.743, -.488), ("decision_pages", 17.5, -.783, -.524),
         ("shortest_reading", 11, .758, .461), ("longest_reading", 27.5, .741, .582)]
rows = []
for m, median, r34, r40 in ADAMS:
    r = stats.pearsonr(year[main], A.loc[main, m])
    ci = r.confidence_interval(.95)
    rows.append(dict(measure=m, median_adams=median, median_main=A.loc[main, m].median(), r_adams_34=r34, r_adams_40=r40,
                     r_main=r.statistic, ci_low=ci.low, ci_high=ci.high))
save(pd.DataFrame(rows), "adams_2019.csv", index=False)
montgomery = author[main] == "R. A. Montgomery"
save(pd.DataFrame([dict(measure=m, mean_montgomery=A.loc[main, m][montgomery].mean(), mean_others=A.loc[main, m][~montgomery].mean(),
                        p=stats.ttest_ind(A.loc[main, m][montgomery], A.loc[main, m][~montgomery], equal_var=False).pvalue)
                   for m in ("endings", "decision_pages")]), "adams_2019_montgomery.csv", index=False)
