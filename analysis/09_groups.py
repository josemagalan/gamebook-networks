"""Step 9. Structural groups (Section 5.5, Figure 5a, Table S8 and Figure S1).

Usage: python analysis/09_groups.py [--choice-only]
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

import _path  # noqa: F401
from _scenario import CHOICE_ONLY, FOLDER, keep
from gamebooks.data import RESULTS, SEED, read_table, save
from gamebooks.features import SHAPE, SIZE, feature_table

K = 4


def space(X):
    """Principal components that keep 90% of the variance of the standardised features."""
    Z = StandardScaler().fit_transform(X)
    return PCA(.9).fit(Z).transform(Z)


def partition(Z, k, method="k-means", seed=0):
    if method == "Ward":
        return AgglomerativeClustering(k).fit_predict(Z)
    if method == "Gaussian mixture":
        return GaussianMixture(k, covariance_type="diag", n_init=3, reg_covar=1e-3, random_state=seed).fit_predict(Z)
    return KMeans(k, n_init=10, random_state=seed).fit_predict(Z)


def without_groups(X, rng):
    """Continuous cloud with the same marginal distributions and rank correlations (Gaussian copula)."""
    n, p = X.shape
    normal = stats.norm.ppf((stats.rankdata(X, axis=0) - .5) / n)
    G = rng.multivariate_normal(np.zeros(p), np.corrcoef(normal.T), n, method="eigh")
    ordered = np.sort(X, 0)
    return np.column_stack([ordered[np.argsort(np.argsort(G[:, j])), j] for j in range(p)])


def name_groups(groups, features):
    """Looping: most nodes in loops; reconverging: most reconvergence among the rest; then by decisions."""
    m = features.groupby(groups)[["in_loops", "reconverging", "decisions"]].median()
    looping = m.in_loops.idxmax()
    reconverging = m.drop(looping).reconverging.idxmax()
    small, large = m.drop([looping, reconverging]).decisions.sort_values().index
    return groups.map({looping: "Looping", reconverging: "Reconverging", large: "Large tree", small: "Small tree"})


features = feature_table("A", keep)
X = features[SIZE + SHAPE].values
Z = space(X)
groups = pd.Series(partition(Z, K), features.index)
named = name_groups(groups, features)
save(pd.DataFrame(dict(group=named)), FOLDER + "groups.csv", index_label="book")

# how far the partition depends on the sample and on the treatment of endings
def groups_of(option, keep_row=keep):
    f = feature_table(option, keep_row)
    g = pd.Series(partition(space(f[SIZE + SHAPE].values), K), f.index)
    return g, name_groups(g, f)


def agreement(name, one, other):
    both = one[0].index.intersection(other[0].index)
    return dict(comparison=name, works=len(both), adjusted_rand=adjusted_rand_score(one[0][both], other[0][both]),
                moved=(one[1][both] != other[1][both]).sum())


option_a, option_b = (groups, named), groups_of("B")
if CHOICE_ONLY:
    rows = [agreement(f"with and without the 16 works, option {o}", g, groups_of(o, lambda r: True)) for o, g in (("A", option_a), ("B", option_b))]
else:
    rows = [agreement("options A and B", option_a, option_b),
            agreement("with and without the gallery networks", option_a, groups_of("A", lambda r: r.network_source == "own"))]
save(pd.DataFrame(rows), FOLDER + "groups_agreement.csv", index=False)

if not CHOICE_ONLY:
    m = read_table(RESULTS / "measures_A.csv").set_index("book").loc[features.index]
    table = m[["pages", "decisions", "endings", "reconverging_options", "share_in_loops", "treeness"]].groupby(named).median()
    table.insert(0, "works", named.value_counts())
    save(table, "groups_medians.csv", index_label="group")

    n, collection = len(Z), features.collection.values
    clouds = [space(without_groups(X, np.random.default_rng([SEED, i]))) for i in range(50)]
    rows = []
    for k in range(2, 11):
        base = {q: partition(Z, k, q) for q in ("k-means", "Ward", "Gaussian mixture")}

        def on_subsample(i):
            s = np.random.default_rng([SEED, k, i]).choice(n, int(.8 * n), replace=False)
            return adjusted_rand_score(base["k-means"][s], partition(Z[s], k, seed=i))

        stability = Parallel(-1)(delayed(on_subsample)(i) for i in range(40))
        null = Parallel(-1)(delayed(lambda W: silhouette_score(W, partition(W, k)))(W) for W in clouds)
        rng = np.random.default_rng(SEED)
        ami = adjusted_mutual_info_score(collection, base["k-means"])
        by_chance = np.array([adjusted_mutual_info_score(rng.permutation(collection), base["k-means"]) for _ in range(200)])
        rows.append(dict(k=k, silhouette=silhouette_score(Z, base["k-means"]), silhouette_without_groups=np.mean(null), stability=np.mean(stability),
                         agreement_ward=adjusted_rand_score(base["k-means"], base["Ward"]),
                         agreement_mixture=adjusted_rand_score(base["k-means"], base["Gaussian mixture"]),
                         agreement_collections=ami, p_collections=(1 + (by_chance >= ami).sum()) / 201))
    save(pd.DataFrame(rows), "groups_quality.csv", index=False)
