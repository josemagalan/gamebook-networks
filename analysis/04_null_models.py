"""Step 4. The 90 books against the null models (Section 4.2, Tables 2 and S2)."""
import numpy as np
import pandas as pd

import _path  # noqa: F401
from gamebooks.data import RESULTS, corpus, load_books, read_table, save
from gamebooks.null_models import MODELS, TREES
from gamebooks.stats import benjamini_hochberg

MEASURES = ["decisions_per_reading", "depth_first_ending", "depth_mean", "depth_max", "depth_sd", "ending_evenness", "likeliest_ending",
            "compactness", "stratum", "compactness_decisions", "stratum_decisions", "treeness", "partial_bottleneck",
            "share_in_loops", "triad_021C", "triad_021D", "triad_021U", "triad_030T", "triad_030C"]
OUT = RESULTS / "null_replicates"


def contrast(observed, replicates):
    """The statistic is the mean over books; two-sided p from the distance to the mean of the replicates."""
    null, obs = np.nanmean(replicates, 0), np.nanmean(observed)
    centre = null.mean()
    if null.std() < 1e-12:                       # fixed by construction
        p = np.nan
    else:
        p = (1 + np.sum(np.abs(null - centre) >= abs(obs - centre) - 1e-12)) / (len(null) + 1)
    low, high = np.percentile(null, [2.5, 97.5])
    return dict(observed=obs, expected=centre, null_low=low, null_high=high, p=p)


main, _ = corpus(load_books())
for option in "AB":
    table = read_table(RESULTS / f"measures_{option}.csv").set_index("book")
    files = {b: np.load(OUT / f"{b}_{option}.npz" if (OUT / f"{b}_{option}.npz").exists() else OUT / f"{b}_A.npz") for b in main}

    def replicates(model, measure, books=main):
        return np.array([files[b][f"{model}|{measure}"] for b in books])

    rows = [dict(model=model, measure=m, **contrast(table.loc[main, m], replicates(model, m)))
            for model in MODELS for m in MEASURES if model not in TREES or m not in ("compactness", "stratum")]
    result = pd.DataFrame(rows)
    result["q"] = result.groupby("model").p.transform(benjamini_hochberg)
    save(result, f"null_models_{option}.csv", index=False)

    if option == "A":
        others = [b for b in main if b != "05"]
        trees = [b for b in main if table.reconverging_options[b] == 0]
        rows = [dict(check="shortcuts without book 05 (Harlowe Thrombey)", model=m,
                     **contrast(table.triad_030T[others], replicates(m, "triad_030T", others))) for m in MODELS if m not in TREES]
        rows += [dict(check="treeness of the books without reconvergence", model="tree",
                      **contrast(table.treeness[trees], replicates("tree", "treeness", trees)))]
        rows += [dict(check="share of option links kept by the replicates", model=m,
                      observed=np.mean([files[b][f"{m}|links_kept"] for b in main])) for m in MODELS if m not in TREES]
        save(pd.DataFrame(rows), "null_models_checks.csv", index=False)
