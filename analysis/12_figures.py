"""Step 12. Figures 1 to 6 of the article, from the tables in results/. Computes nothing new."""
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

FIGURES.mkdir(parents=True, exist_ok=True)
BLUE, LIGHT, ORANGE, YELLOW, PURPLE, GREY = "#0072B2", "#7FC4EE", "#D55E00", "#E69F00", "#5B2A6E", "#6B6B6B"
BASE = {"axes.labelsize": 9, "axes.titlesize": 9, "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False}
# Labels of the collections with at least eight works: published title [original series]. No brackets when the series was
# first published under that name; an asterisk marks those whose networks all come from the gallery.
NAMES = {
    "ETPA": "Main corpus (Timun Mas) [CYOA]", "GA": "Globo Azul\n[CYOA for Younger Readers]", "DD": "D&D Aventura sin fin\n[Endless Quest]",
    "AI": "Atlántida, not in main corpus\n[CYOA]", "SO": "S.O.S.", "MV": "Multiaventura", "TT": "La Máquina del Tiempo\n[Time Machine]",
    "PE": "Escalofrío\n[Choose Your Own Nightmare]", "RG": "El reto de las galaxias\n[Star Challenge]",
    "MG": "Magos y Guerreros\n[Wizards, Warriors & You]", "LT": "La Torre y la Flor [Twistaplot]", "WD": "Walt Disney [CYOA: Walt Disney]",
    "TW": "Twistaplot", "TJ": "Transformers Junior\n[Find Your Fate Junior]", "LV": "La Torre y la Flor [Pick-a-Path]",
    "EM": "Encuentra tu propio misterio\n[Plot-Your-Own Horror Stories]", "ART": "Artemisa [CYOA]", "IJ": "Indiana Jones [Find Your Fate]",
    "WW": "Which Way Books*", "CY": "CYOA, other titles*", "YR": "CYOA for Younger Readers*", "EQ": "Endless Quest, other titles*",
    "MC": "Making Choices*", "SS": "Scream Shop*", "JI": "El joven Indiana Jones [CYOA:\nYoung Indiana Jones Chronicles]", "PP": "Pick-a-Path"}


def table(name, **kwargs):
    return read_table(RESULTS / f"{name}.csv", **kwargs)


def style(font, ticks, dpi, **extra):
    plt.rcdefaults()
    plt.rcParams.update(BASE | {"font.size": font, "xtick.labelsize": ticks, "ytick.labelsize": ticks, "savefig.dpi": dpi} | extra)


def finish(fig, name):
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)


def panel(ax, letter, x, y):
    ax.text(x, y, letter, transform=ax.transAxes, weight="bold", fontsize=10)


def figure_1():
    labels = {"decisions_per_reading": "Decisions per reading", "depth_first_ending": "Depth of first ending", "depth_mean": "Mean depth of endings",
              "depth_max": "Maximum depth", "ending_evenness": "Evenness of endings", "likeliest_ending": "Probability of the likeliest ending"}
    data = pd.read_csv(RESULTS / "null_models_A.csv")
    fig, ax = plt.subplots(figsize=(7.1, 3.3), layout="constrained")
    for j, (model, label, marker, colour) in enumerate((("tree", "Random tree", "o", BLUE), ("distance", "Distance", "s", ORANGE), ("strict", "Strict", "^", GREY))):
        d = data[data.model == model].set_index("measure").loc[list(labels)]
        x, low, high = (100 * d[c] / d.observed for c in ("expected", "null_low", "null_high"))
        ax.errorbar(x, np.arange(6) + (j - 1) * .24, xerr=[x - low, high - x], fmt=marker, color=colour, ms=4.5, lw=1.2, label=label)
    ax.axvline(100, color="black", lw=1)
    ax.set_yticks(range(6), list(labels.values()))
    ax.invert_yaxis()
    ax.set_xlim(84, 120)
    ax.set_xlabel("Expected under the null model (observed mean of the 90 books = 100)")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=3)
    finish(fig, "fig1_null_models")


def figure_2():
    d = pd.read_csv(RESULTS / "collections_medians.csv").set_index("collection")
    d = d[d.books >= 4]
    main, rest = d.loc["ETPA"], d.drop("ETPA")
    fig, ax = plt.subplots(figsize=(7.1, 5.0), layout="constrained")
    ax.scatter(rest.endings, 100 * rest.reconverging_options, s=5 * rest.books + 8, color="#8A8A8A", alpha=.65, lw=.5, ec="#4D4D4D")
    ax.scatter(main.endings, 100 * main.reconverging_options, s=5 * main.books, color=ORANGE, ec="black", lw=.8, zorder=3)
    for text, x, y in (("La Máquina del Tiempo (Timun Mas) [Time Machine]", 2.3, 51.6), ("Escape from Tenopia*", 3.5, 55.2),
                       ("Decide tu mejor aventura [Make Your Own Adventure]", 3, 47.2), ("Transformers (Corgi)", 7.8, 43.9),
                       ("D&D Aventura sin fin [Endless Quest]", 18.4, 24.6), ("Endless Quest, other titles*", 14.6, 27.5), ("S.O.S.", 6.3, 34),
                       ("El reto de\nlas galaxias\n[Star Challenge]", 38, -5.9), ("Which Way\nBooks*", 37.3, 4.4),
                       ("Encuentra tu propio\nmisterio [Plot-Your-\nOwn Horror Stories]", 27.6, -8.3),
                       ("Globo Azul\n[CYOA for\nYounger Readers]", .6, -8.3), ("Escalofrío\n[Choose Your\nOwn Nightmare]", 9.6, -8.3),
                       ("Making Choices*", 32, 20), ("Magos y Guerreros\n[Wizards, Warriors & You]", 21.1, 18.1),
                       ("CYOA, other titles*", 12, 7.2), ("La Torre y la Flor\n[Twistaplot]", 26.9, 9.6)):
        ax.text(x, y, text)
    ax.text(22, -8.3, "Main corpus\n(Timun Mas, 90)\n[CYOA]", fontweight="bold", ha="center")
    ax.text(1, 1, "* all networks from the Transverse Reading Gallery", transform=ax.transAxes, ha="right", va="top")
    ax.set(xlabel="Endings per book (collection median)", ylabel="Reconverging options (%, collection median)", xlim=(-1, 46), ylim=(-9.5, 59))
    finish(fig, "fig2_collections")


def figure_3():
    books = load_books()
    main, _ = corpus(books)
    m, year = table("measures_A").set_index("book").loc[main], books.year[main]
    jitter = np.random.default_rng(1)
    periods = [(1976, 1983), (1984, 1986), (1987, 1990), (1991, 1996)]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.9), layout="constrained")
    for ax, k, label, letter, at in zip(axes, ["decisions", "pages_per_reading"], ["Decisions per book", "Pages per random reading"], "ab", [(.03, .05), (.03, .92)]):
        ax.scatter(year + jitter.uniform(-.25, .25, len(main)), m[k], s=11, color=BLUE, alpha=.5, lw=0, label="One book")
        ax.plot([(a + b) / 2 for a, b in periods], [m[k][year.between(a, b)].median() for a, b in periods], "-D", color="black", ms=5, lw=1.4, label="Period median")
        ax.set(xlabel="Year of the original edition", ylabel=label, xlim=(1974.5, 1997.5), xticks=range(1975, 2000, 5))
        ax.set_ylim(0)
        panel(ax, letter, -.14, 1.02)
        ax.text(*at, f"ρ = {year.corr(m[k], method='spearman'):.2f}".replace("-", "−"), transform=ax.transAxes)
    axes[0].legend(loc="upper right")
    finish(fig, "fig3_year")


def figure_4():
    f, group = feature_table(), table("groups").set_index("book").group
    group = group.reindex(f.index)
    looks = [("Large tree", BLUE, "o", ""), ("Small tree", LIGHT, "s", "////"), ("Reconverging", YELLOW, "^", "...."), ("Looping", PURPLE, "D", "xx")]
    Z = StandardScaler().fit_transform(f[SIZE + SHAPE])
    pca = PCA(2).fit(Z)
    points, share = pca.transform(Z), pca.explained_variance_ratio_ * 100
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 7.4), gridspec_kw={"width_ratios": [1, .85], "wspace": 1.05})
    for name, colour, marker, _ in looks:
        q = (group == name).values
        a.scatter(*points[q].T, s=13, c=colour, marker=marker, edgecolor="#333333", linewidth=.3, alpha=.85, label=f"{name} ({q.sum()})")
    a.margins(.05)
    a.set(xlabel=f"First axis ({share[0]:.0f}% of variance)", ylabel=f"Second axis ({share[1]:.0f}%)")
    a.legend(loc="lower center", bbox_to_anchor=(.42, 1.0), ncol=2, handletextpad=.2, columnspacing=.9)
    t = pd.crosstab(f.collection, group)
    t = t[t.sum(axis=1) >= 8]
    n = t.sum(axis=1)
    t = (t.div(n, axis=0) * 100).sort_values(["Large tree", "Reconverging", "Looping"])
    left = np.zeros(len(t))
    for name, colour, _, hatch in looks:
        b.barh(range(len(t)), t[name], left=left, color=colour, hatch=hatch, edgecolor="white", linewidth=.4)
        left += t[name].values
    b.set_yticks(range(len(t)), [f"{NAMES[c]} ({n[c]})" for c in t.index], linespacing=.95)
    b.set(xlim=(0, 100), ylim=(-.6, len(t) - .4), xlabel="Books in the collection (%)")
    b.tick_params(axis="y", length=0)
    panel(a, "a", -.2, 1.08)
    panel(b, "b", -1.05, 1.08)
    finish(fig, "fig4_groups")


def chance_line(ax, rows):
    ax.axvline(100 / 18, color=GREY, lw=.9, ls="--")
    ax.text(100 / 18 + 1.5, rows - .45, "chance", fontsize=8, color=GREY, va="center")
    ax.set(ylim=(-.6, rows - .1), xlabel="Balanced accuracy (%)")


def figure_5():
    r = pd.read_csv(RESULTS / "recognition.csv")
    r = r[r.problem == "18 collections"].set_index("features")
    labels = {"year": "Year only", "pages": "Pages only", "decisions and endings": "Decisions and endings only", "types of ending": "Types of ending only",
              "shape": "Shape only", "size": "Size only", "size and shape": "Size and shape", "size, shape and types of ending": "Size, shape and endings",
              "year and size": "Year and size", "year, size, shape and types of ending": "Year, size, shape and endings"}
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 5.8), gridspec_kw={"width_ratios": [1, 1], "wspace": 1.0})
    for i, k in enumerate(reversed(labels)):
        a.plot([r.ci_low[k] * 100, r.ci_high[k] * 100], [i, i], color=BLUE, lw=1.4)
        a.plot(r.balanced_accuracy[k] * 100, i, "o", color=BLUE, ms=5)
    chance_line(a, len(labels))
    a.set_yticks(range(len(labels)), list(labels.values())[::-1])
    a.set_xlim(0, 85)
    size, everything = "size", "size, shape and types of ending"
    p = (table("recognition_books").groupby("collection")[[size, everything]].mean() * 100).sort_values(everything)
    y = np.arange(len(p))
    b.hlines(y, p.min(axis=1), p.max(axis=1), color="#BBBBBB", lw=1.2, zorder=1)
    b.scatter(p[size], y, marker="o", facecolor="white", edgecolor=BLUE, s=24, label="Size only", zorder=2, clip_on=False)
    b.scatter(p[everything], y, marker="D", color="#C75B00", s=18, label="Size, shape and endings", zorder=3, clip_on=False)
    b.set_yticks(y, [NAMES[c] for c in p.index], linespacing=.95)
    b.set(xlim=(-3, 103), ylim=(-.6, len(p) - .4), xlabel="Books correctly assigned (%)")
    b.legend(loc="lower center", bbox_to_anchor=(.35, 1.0), ncol=2, handletextpad=.1, columnspacing=.8)
    panel(a, "a", -.9, 1.03)
    panel(b, "b", -.95, 1.03)
    finish(fig, "fig5_recognition")


def figure_6():
    m = pd.read_csv(RESULTS / "models_with_endings.csv")
    everything = m[m.features == "size, shape and types of ending"].set_index("model").sort_values("balanced_accuracy")
    size = m[m.features == "size"].set_index("model").reindex(everything.index)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 6.0), gridspec_kw={"width_ratios": [1, .95], "wspace": 1.0})
    y = np.arange(len(everything))
    a.hlines(y + .13, size.ci_low * 100, size.ci_high * 100, color=BLUE, lw=.9)
    a.scatter(size.balanced_accuracy * 100, y + .13, facecolor="white", edgecolor=BLUE, s=22, zorder=3, label="Size only")
    a.hlines(y - .13, everything.ci_low * 100, everything.ci_high * 100, color="#C75B00", lw=1.4)
    a.scatter(everything.balanced_accuracy * 100, y - .13, color="#C75B00", marker="D", s=18, zorder=3, label="Size, shape and endings")
    chance_line(a, len(y))
    a.set_yticks(y, everything.index)
    a.set_xlim(0, 80)
    a.legend(loc="lower center", bbox_to_anchor=(.2, 1.0), ncol=2, handletextpad=.1, columnspacing=.8)
    players = {"pages": "Pages", "decisions and endings": "Decisions\nand\nendings", "shape": "Shape", "types of ending": "Types of\nending"}
    w = pd.read_csv(RESULTS / "shapley_collections.csv").pivot(index="collection", columns="players", values="shapley")[list(players)] * 100
    w = w.loc[w.sum(axis=1).sort_values(ascending=False).index]
    w = pd.concat([w.mean().to_frame("Mean").T, w])
    b.imshow(w.values, cmap="PuOr_r", vmin=-60, vmax=60, aspect="auto")
    for (i, j), x in np.ndenumerate(w.values):
        b.text(j, i, f"{round(x) + 0:d}".replace("-", "−"), ha="center", va="center", fontsize=7, color="white" if abs(x) > 38 else "black")
    b.axhline(.5, color="black", lw=1)
    b.set_xticks(range(4), list(players.values()))
    b.set_yticks(range(len(w)), [NAMES.get(c, c) for c in w.index], linespacing=.95)
    b.tick_params(length=0)
    b.xaxis.tick_top()
    b.spines[:].set_visible(False)
    b.text(1.5, len(w) + .1, "Points of accuracy\ncontributed (Shapley)", ha="center", va="top", fontsize=9)
    panel(a, "a", -.85, 1.06)
    panel(b, "b", -.95, 1.06)
    finish(fig, "fig6_models_shapley")


style(8, 8, 300)
figure_1()
figure_2()
figure_3()
style(9, 7, 400, **{"legend.fontsize": 8, "ytick.major.pad": 3, "savefig.bbox": "tight"})
figure_4()
figure_5()
figure_6()
