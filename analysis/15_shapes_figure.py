"""Step 15. Figure 2 of the article: four small networks that show the shapes the measures describe."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

import _path  # noqa: F401
from gamebooks.data import FIGURES
from gamebooks.palette import DECISION, ENDING, INK, LINK, MERGE, SOFT

FIGURES.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 7.5, "pdf.fonttype": 42})
# Title, explanation, positions of the nodes, links, link beyond a tree and curvature of that link. Node 1 is the start.
SHAPES = [
    ("Tree", "Paths only separate",
     {1: (2, 3), 2: (1, 2), 3: (3, 2), 4: (.5, 1), 5: (1.5, 1), 6: (2.5, 1), 7: (3.5, 1)}, [(1, 2), (1, 3), (2, 4), (2, 5), (3, 6), (3, 7)], None, 0),
    ("Reconvergence", "Two paths meet again",
     {1: (2, 3), 2: (1, 2), 3: (3, 2), 4: (.5, 1), 5: (2, 1), 7: (3.5, 1)}, [(1, 2), (1, 3), (2, 4), (2, 5), (3, 5), (3, 7)], (3, 5), 0),
    ("Loop", "A choice leads back",
     {1: (2, 3), 2: (1, 2), 3: (3, 2), 4: (.5, 1), 5: (1.5, 1), 7: (3.5, 1)}, [(1, 2), (1, 3), (2, 4), (2, 5), (3, 7), (3, 1)], (3, 1), .45),
    ("Partial bottleneck", "Endings behind one decision",
     {1: (2, 3), 2: (1, 2.35), 3: (3, 2.35), 4: (2, 1.75), 7: (.5, 1), 8: (3.5, 1), 5: (1.5, 1), 6: (2.5, 1)},
     [(1, 2), (1, 3), (2, 7), (2, 4), (3, 8), (3, 4), (4, 5), (4, 6)], (3, 4), 0)]


def excess(nodes, links):
    """Links beyond the N - 1 of a tree, and options (links leaving nodes with more than one exit)."""
    exits = {u: sum(a == u for a, _ in links) for u in nodes}
    return len(links) - len(nodes) + 1, sum(k for k in exits.values() if k > 1)


if __name__ == "__main__":
    fig, axes = plt.subplots(1, 4, figsize=(183 / 25.4, 50 / 25.4))
    fig.subplots_adjust(left=.005, right=.995, top=.80, bottom=.13, wspace=.04)
    for ax, letter, (title, meaning, at, links, extra, bend) in zip(axes, "abcd", SHAPES):
        beyond, options = excess(at, links)
        assert beyond == (extra is not None)
        for u, v in links:
            new = (u, v) == extra
            ax.add_patch(FancyArrowPatch(at[u], at[v], arrowstyle="-|>", mutation_scale=7, shrinkA=5, shrinkB=5, color=MERGE if new else LINK, lw=1.5 if new else 1,
                                         ls=(0, (2.6, 1.3)) if new else "-", connectionstyle=f"arc3,rad={bend if new else 0}", zorder=2 if new else 1))
        for u, (x, y) in at.items():
            decision = any(a == u for a, _ in links)
            ax.scatter(x, y, s=62 if decision else 50, c=DECISION if decision else ENDING, marker="o" if decision else "s", lw=.6, ec="white", zorder=3)
        if title == "Partial bottleneck":
            ax.scatter(*at[4], s=135, fc="none", ec=INK, lw=1.1, zorder=3)
        ax.set(xlim=(0, 4), ylim=(.75, 3.25))
        ax.axis("off")
        ax.text(0, 1.21, letter, transform=ax.transAxes, weight="bold", fontsize=10, color=INK, va="center")
        ax.text(.09, 1.21, title, transform=ax.transAxes, weight="bold", fontsize=8.5, color=INK, va="center")
        ax.text(.09, 1.08, meaning, transform=ax.transAxes, fontsize=7, color=SOFT, va="center")
    axes[0].text(1.72, 3, "Start", ha="right", va="center", fontsize=7, color=SOFT)
    keys = [Line2D([], [], marker="o", ls="", color=DECISION, ms=6), Line2D([], [], marker="s", ls="", color=ENDING, ms=5.6), Line2D([], [], color=MERGE, lw=1.5, ls=(0, (2.6, 1.3))),
            Line2D([], [], marker="o", ls="", mfc="none", mec=INK, mew=1.1, ms=8)]
    fig.legend(keys, ["Decision", "Ending", "Link beyond a tree", "Bottleneck decision"], loc="lower center", ncol=4, frameon=False, fontsize=7, handletextpad=.5, columnspacing=2.2, borderaxespad=.1)
    fig.savefig(FIGURES / "fig2_shapes.png", dpi=600)
    fig.savefig(FIGURES / "fig2_shapes.pdf")
