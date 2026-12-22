"""Effect sizes, resampling and corrections (Section 4.3)."""
import numpy as np
import pandas as pd

from .data import SEED


def cliff_delta(a, b):
    """Cliff's delta: P(a > b) - P(a < b)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    return np.sign(a[:, None] - b[None, :]).mean()


def compare(table, measures, main, others, collection, n_boot=2000):
    """Main books against others: medians and Cliff's delta, with a bootstrap over collections and books."""
    rng = np.random.default_rng(SEED)
    values = table[measures].values.astype(float)
    pos = {b: i for i, b in enumerate(table.index)}
    groups = [np.array([pos[b] for b in others if collection[b] == c]) for c in sorted(set(collection[others]))]
    main_pos = np.array([pos[b] for b in main])
    boot = np.empty((n_boot, len(measures)))
    for k in range(n_boot):
        other = np.concatenate([rng.choice(groups[g], len(groups[g])) for g in rng.integers(0, len(groups), len(groups))])
        mine = rng.choice(main_pos, len(main_pos))
        boot[k] = [cliff_delta(values[mine, j], values[other, j]) for j in range(len(measures))]
    return pd.DataFrame([dict(
        measure=m, n_main=int(table.loc[main, m].notna().sum()), n_others=int(table.loc[others, m].notna().sum()),
        median_main=table.loc[main, m].median(), median_others=table.loc[others, m].median(),
        delta=cliff_delta(table.loc[main, m], table.loc[others, m]),
        ci_low=np.nanpercentile(boot[:, j], 2.5), ci_high=np.nanpercentile(boot[:, j], 97.5),
    ) for j, m in enumerate(measures)])


def benjamini_hochberg(p):
    p = np.asarray(p, float)
    q = np.full(len(p), np.nan)
    ok = ~np.isnan(p)
    x = p[ok]
    order = np.argsort(x)
    adjusted = np.minimum.accumulate((x[order] * len(x) / np.arange(1, len(x) + 1))[::-1])[::-1]
    r = np.empty(len(x))
    r[order] = np.minimum(adjusted, 1)
    q[ok] = r
    return q
