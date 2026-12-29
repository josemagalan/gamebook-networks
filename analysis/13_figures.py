"""Step 13. Figures 3 to 6 of the article and S1 to S3 of its supplement, from the tables in results/. Computes nothing new."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import _path  # noqa: F401
from gamebooks.data import FIGURES, RESULTS, corpus, load_books, read_table
from gamebooks.features import SHAPE, SIZE, feature_table
from gamebooks.palette import BOOKS, MERGE, MERGE_LIGHT, OTHERS, SOFT, SWAP, TREE, TREE_LIGHT

FIGURES.mkdir(parents=True, exist_ok=True)
BASE = {"font.family": ["Liberation Sans", "DejaVu Sans"], "axes.labelsize": 9, "axes.titlesize": 9, "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False}
# Labels of the original series with at least eight works. Brackets give the original series of those read in translation;
# an asterisk marks those whose networks all come from the gallery.
NAMES = {
    "CYOA": "Choose Your Own Adventure", "GA": "Globo Azul [CYOA for\nYounger Readers]", "DD": "Endless Quest", "SO": "S.O.S.", "MV": "Multiaventura",
    "TT": "La Máquina del Tiempo\n[Time Machine]", "PE": "Escalofrío [Choose\nYour Own Nightmare]", "RG": "El reto de las galaxias\n[Star Challenge]",
    "MG": "Magos y Guerreros\n[Wizards, Warriors & You]", "WD": "Walt Disney\n[CYOA: Walt Disney]", "TW": "Twistaplot",
    "TJ": "Transformers [Find\nYour Fate Junior]", "EM": "Encuentra tu propio misterio\n[Plot-Your-Own Horror Stories]",
    "IJ": "Indiana Jones\n[Find Your Fate]", "WW": "Which Way Books*", "MC": "Making Choices*", "SS": "Scream Shop*", "GV": "Globo Verde [Your First\nAdventure]",
    "JI": "El joven Indiana Jones [CYOA:\nYoung Indiana Jones Chronicles]", "PP": "Pick-a-Path", "DA": "Tú eres quien defiende\na los animales"}


def table(name, **kwargs):
    return read_table(RESULTS / f"{name}.csv", **kwargs)


def style(font, ticks, dpi, **extra):
    plt.rcdefaults()
    plt.rcParams.update(BASE | {"font.size": font, "xtick.labelsize": ticks, "ytick.labelsize": ticks, "savefig.dpi": dpi} | extra)


def finish(fig, name):
    fig.savefig(FIGURES / f"{name}.png")
    fig.savefig(FIGURES / f"{name}.pdf")
    plt.close(fig)


def panel(ax, letter, x, y):
    ax.text(x, y, letter, transform=ax.transAxes, weight="bold", fontsize=10)


def figure_3():
    labels = {"decisions_per_reading": "Decisions per reading", "depth_first_ending": "Depth of first ending", "depth_mean": "Mean depth of endings",
              "depth_sd": "Spread of ending depths (SD)", "ending_evenness": "Evenness of endings", "likeliest_ending": "Probability of the likeliest ending"}
    data = pd.read_csv(RESULTS / "null_models_A.csv")
    fig, ax = plt.subplots(figsize=(7.1, 3.3), layout="constrained")
    for j, (model, label, marker, colour, fill) in enumerate((("tree", "Growing tree", "o", TREE, TREE), ("late", "Late-ending tree", "D", TREE, "white"),
                                                              ("distance", "Distance", "s", SWAP, SWAP), ("strict", "Strict", "^", SWAP, "white"))):
        d = data[data.model == model].set_index("measure").loc[list(labels)]
        x, low, high = (100 * d[c] / d.observed for c in ("expected", "null_low", "null_high"))
        ax.errorbar(x, np.arange(6) + (j - 1.5) * .2, xerr=[x - low, high - x], fmt=marker, color=colour, mfc=fill, ms=4.5, lw=1.2, label=label)
    ax.axvline(100, color=BOOKS, lw=1.4)
    ax.set_yticks(range(6), list(labels.values()))
    ax.invert_yaxis()
    ax.set_xlim(82, 124)
    ax.set_xlabel("Expected under the null model (observed mean of the 90 books = 100)")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=4)
    finish(fig, "fig3_null_models")


def figure_4():
    d = pd.read_csv(RESULTS / "collections_medians.csv").set_index("collection")
    d = d[d.books >= 4]
    main, rest = d.loc["ETPA"], d.drop("ETPA")
    fig, ax = plt.subplots(figsize=(7.1, 5.2), layout="constrained")
    ax.scatter(rest.endings, 100 * rest.reconverging_options, s=5 * rest.books + 8, color=OTHERS, alpha=.65, lw=.5, ec=SOFT)
    ax.scatter(main.endings, 100 * main.reconverging_options, s=5 * main.books, color=BOOKS, ec="white", lw=.8, zorder=3)
    for c, text, x, y in (("TT", "La Máquina del Tiempo (Timun Mas) [Time Machine]", 4, 51.6), ("ET", "Escape from Tenopia*", 4.6, 55.4),
                          ("DM", "Decide tu mejor aventura [Make Your Own Adventure]", 4, 47.8), ("TF", "Transformers (Corgi)", 9, 43.9),
                          ("DD", "D&D Aventura sin fin [Endless Quest]", 19.4, 24.1), ("EQ", "Endless Quest, other titles*", 15.6, 28), ("SO", "S.O.S.", 7.6, 33.8),
                          ("RG", "El reto de\nlas galaxias\n[Star Challenge]", 38.4, -11), ("WW", "Which Way\nBooks*", 38.4, 5.5),
                          ("EM", "Encuentra tu propio\nmisterio [Plot-Your-\nOwn Horror Stories]", 28.2, -11),
                          ("GA", "Globo Azul\n[CYOA for\nYounger Readers]", 1, -11), ("PE", "Escalofrío\n[Choose Your\nOwn Nightmare]", 10.2, -11),
                          ("MC", "Making Choices*", 33, 21), ("MG", "Magos y Guerreros\n[Wizards, Warriors & You]", 22, 19.4),
                          ("CY", "CYOA, other titles*", 11, 8.4), ("LT", "La Torre y la Flor\n[Twistaplot]", 28, 10.4)):
        ax.annotate(text, (d.endings[c], 100 * d.reconverging_options[c]), (x, y), arrowprops=dict(arrowstyle="-", color="#4D4D4D", lw=.6, shrinkA=1, shrinkB=2))
    ax.annotate("Main corpus\n(Timun Mas, 90)\n[CYOA]", (main.endings, 100 * main.reconverging_options), (19.4, -11), fontweight="bold",
                arrowprops=dict(arrowstyle="-", color="black", lw=.8, shrinkA=1, shrinkB=2))
    ax.text(1, 1, "* all networks from the Transverse Reading Gallery", transform=ax.transAxes, ha="right", va="top")
    ax.set(xlabel="Endings per book (collection median)", ylabel="Reconvergence (%, collection median)", xlim=(-1, 46), ylim=(-12.5, 59),
           yticks=range(0, 60, 10))
    finish(fig, "fig4_collections")


def figure_5():
    books = load_books()
    main, _ = corpus(books)
    m, year = table("measures_A").set_index("book").loc[main], books.year[main]
    jitter = np.random.default_rng(1)
    periods = [(1976, 1983), (1984, 1986), (1987, 1990), (1991, 1996)]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.9), layout="constrained")
    for ax, k, label, letter, at in zip(axes, ["decisions", "pages_per_reading"], ["Decisions per book", "Pages per random reading"], "ab", [(.03, .05), (.03, .92)]):
        ax.scatter(year + jitter.uniform(-.25, .25, len(main)), m[k], s=11, color=BOOKS, alpha=.35, lw=0, label="One book")
        ax.plot([year[year.between(a, b)].mean() for a, b in periods], [m[k][year.between(a, b)].median() for a, b in periods], "-D", color=BOOKS, ms=5, lw=1.4, label="Period median")
        if k == "decisions":                     # decline that stops, fitted to the logarithm of decisions (step 8)
            t = pd.read_csv(RESULTS / "trend_shape.csv").query("books == 'main' and shape == 'decline then level'").iloc[0]
            x, z = np.arange(1976, 1997), np.minimum(year, t.year)
            slope, level = np.polyfit(z, np.log(m[k]), 1)
            ax.plot(x, np.exp(level + slope * np.minimum(x, t.year)), color=SOFT, lw=1.4, ls=(0, (4, 1.5)), label="Fitted decline")
        ax.set(xlabel="Year of the original edition", ylabel=label, xlim=(1974.5, 1997.5), xticks=range(1975, 2000, 5))
        ax.set_ylim(0)
        panel(ax, letter, -.14, 1.02)
        ax.text(*at, f"ρ = {year.corr(m[k], method='spearman'):.2f}".replace("-", "−"), transform=ax.transAxes)
    axes[0].legend(loc="upper right")
    finish(fig, "fig5_year")


SHOWN = {"Large tree": "Large, tree-like", "Small tree": "Small, tree-like"}      # few of these networks are trees in the strict sense
LOOKS = [("Large tree", TREE, "o", ""), ("Small tree", TREE_LIGHT, "s", "////"), ("Reconverging", MERGE_LIGHT, "^", "...."), ("Looping", MERGE, "D", "xx")]


def figure_6():
    f, group = feature_table(), table("groups").set_index("book").group
    group = group.reindex(f.index)
    Z = StandardScaler().fit_transform(f[SIZE + SHAPE])
    pca = PCA(2).fit(Z)
    points, share = pca.transform(Z), pca.explained_variance_ratio_ * 100
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.9), gridspec_kw={"width_ratios": [1.25, 1], "wspace": .85})
    for name, colour, marker, _ in LOOKS:
        q = (group == name).values
        a.scatter(*points[q].T, s=11, c=colour, marker=marker, edgecolor="#333333", linewidth=.3, alpha=.85, label=f"{SHOWN.get(name, name)} ({q.sum()})")
    a.margins(.05)
    a.set(xlabel=f"First axis ({share[0]:.0f}% of variance)", ylabel=f"Second axis ({share[1]:.0f}%)")
    a.legend(loc="lower center", bbox_to_anchor=(.45, 1.0), ncol=2, handletextpad=.2, columnspacing=.9)
    loadings = pd.DataFrame(pca.components_.T, SIZE + SHAPE, ["first", "second"])
    loadings.to_csv(RESULTS / "groups_axes.csv", index_label="feature", float_format="%.3f")

    m = pd.read_csv(RESULTS / "models_with_endings.csv")
    everything = m[m.features == "size, shape and types of ending"].set_index("model").sort_values("balanced_accuracy")
    size = m[m.features == "size"].set_index("model").reindex(everything.index)
    y = np.arange(len(everything))
    b.hlines(y + .15, size.ci_low * 100, size.ci_high * 100, color=BOOKS, lw=.9)
    b.scatter(size.balanced_accuracy * 100, y + .15, facecolor="white", edgecolor=BOOKS, s=20, zorder=3, label="Size only")
    b.hlines(y - .15, everything.ci_low * 100, everything.ci_high * 100, color=BOOKS, lw=1.4)
    b.scatter(everything.balanced_accuracy * 100, y - .15, color=BOOKS, marker="D", s=16, zorder=3, label="Size, shape, endings")
    chance_line(b, len(y), everything.series.iloc[0])
    b.set_yticks(y, everything.index)
    b.set_xlim(0, 85)
    b.legend(loc="lower center", bbox_to_anchor=(.2, 1.0), ncol=2, handletextpad=.1, columnspacing=.8)
    panel(a, "a", -.16, 1.17)
    panel(b, "b", -.85, 1.17)
    finish(fig, "fig6_groups_models")


def figure_s1():
    f, group = feature_table(), table("groups").set_index("book").group
    t = pd.crosstab(f.series, group.reindex(f.index))
    t = t[t.sum(axis=1) >= 8]
    n = t.sum(axis=1)
    t = (t.div(n, axis=0) * 100).sort_values(["Large tree", "Reconverging", "Looping"])
    fig, b = plt.subplots(figsize=(5.6, 5.6))
    left = np.zeros(len(t))
    for name, colour, _, hatch in LOOKS:
        b.barh(range(len(t)), t[name], left=left, color=colour, hatch=hatch, edgecolor="white", linewidth=.4, label=SHOWN.get(name, name))
        left += t[name].values
    b.set_yticks(range(len(t)), [f"{NAMES[c]} ({n[c]})" for c in t.index], linespacing=.95)
    b.set(xlim=(0, 100), ylim=(-.6, len(t) - .4), xlabel="Books in the series (%)")
    b.tick_params(axis="y", length=0)
    b.legend(loc="lower center", bbox_to_anchor=(.35, 1.0), ncol=4, handletextpad=.4, columnspacing=.9)
    finish(fig, "figS1_groups_by_series")


def chance_line(ax, rows, classes):
    ax.axvline(100 / classes, color=SOFT, lw=.9, ls="--")
    ax.text(100 / classes + 1.5, rows - .45, "chance", fontsize=8, color=SOFT, va="center")
    ax.set(ylim=(-.6, rows - .1), xlabel="Balanced accuracy (%)")


def figure_s2():
    r = pd.read_csv(RESULTS / "recognition.csv")
    r = r[r.problem == "series"].set_index("features")
    labels = {"year": "Year only", "pages": "Pages only", "decisions and endings": "Decisions and endings only", "types of ending": "Types of ending only",
              "shape": "Shape only", "size": "Size only", "size and shape": "Size and shape", "size, shape and types of ending": "Size, shape and endings",
              "year and size": "Year and size", "year, size, shape and types of ending": "Year, size, shape and endings"}
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 5.8), gridspec_kw={"width_ratios": [1, 1], "wspace": 1.0})
    for i, k in enumerate(reversed(labels)):
        a.plot([r.ci_low[k] * 100, r.ci_high[k] * 100], [i, i], color=BOOKS, lw=1.4)
        a.plot(r.balanced_accuracy[k] * 100, i, "o", color=BOOKS, ms=5)
    chance_line(a, len(labels), r.classes.iloc[0])
    a.set_yticks(range(len(labels)), list(labels.values())[::-1])
    a.set_xlim(0, 90)
    size, everything = "size", "size, shape and types of ending"
    p = (table("recognition_books").groupby("series")[[size, everything]].mean() * 100).sort_values(everything)
    y = np.arange(len(p))
    b.hlines(y, p.min(axis=1), p.max(axis=1), color=OTHERS, lw=1.2, zorder=1)
    b.scatter(p[size], y, marker="o", facecolor="white", edgecolor=BOOKS, s=24, label="Size only", zorder=2, clip_on=False)
    b.scatter(p[everything], y, marker="D", color=BOOKS, s=18, label="Size, shape and endings", zorder=3, clip_on=False)
    b.set_yticks(y, [NAMES[c] for c in p.index], linespacing=.95)
    b.set(xlim=(-3, 103), ylim=(-.6, len(p) - .4), xlabel="Books correctly assigned (%)")
    b.legend(loc="lower center", bbox_to_anchor=(.35, 1.0), ncol=2, handletextpad=.1, columnspacing=.8)
    panel(a, "a", -.9, 1.03)
    panel(b, "b", -.95, 1.03)
    finish(fig, "figS2_recognition")


def figure_s3():
    players = {"pages": "Pages", "decisions and endings": "Decisions\nand\nendings", "shape": "Shape", "types of ending": "Types of\nending"}
    w = pd.read_csv(RESULTS / "shapley_series.csv").pivot(index="series", columns="players", values="shapley")[list(players)] * 100
    w = w.loc[w.sum(axis=1).sort_values(ascending=False).index]
    w = pd.concat([w.mean().to_frame("Mean").T, w])
    fig, b = plt.subplots(figsize=(3.6, 5.6))
    b.imshow(w.values, cmap="RdGy", vmin=-60, vmax=60, aspect="auto")
    for (i, j), x in np.ndenumerate(w.values):
        b.text(j, i, f"{round(x) + 0:d}".replace("-", "−"), ha="center", va="center", fontsize=7, color="white" if abs(x) > 38 else "black")
    b.axhline(.5, color="black", lw=1)
    b.set_xticks(range(4), list(players.values()))
    b.set_yticks(range(len(w)), [NAMES.get(c, c) for c in w.index], linespacing=.95)
    b.tick_params(length=0)
    b.xaxis.tick_top()
    b.spines[:].set_visible(False)
    finish(fig, "figS3_shapley_by_series")


style(8, 8, 600)
figure_3()
figure_4()
figure_5()
style(8.5, 7, 600, **{"legend.fontsize": 7.5, "ytick.major.pad": 3, "savefig.bbox": "tight"})
figure_6()
figure_s1()
figure_s2()
figure_s3()
