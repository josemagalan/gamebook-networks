"""Step 14. Figure 1 of the article: the process of analysis, with one book as an example (PNG, PDF and editable SVG).

The example is The Cave of Time. The ten books drawn for the human check are never shown one by one.
"""
import random
import re
import xml.etree.ElementTree as ET

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

import _path  # noqa: F401
from gamebooks.data import FIGURES, RESULTS, Networks, corpus, load_books
from gamebooks.measures import decision_measures
from gamebooks.network import contract, distances
from gamebooks.null_models import Rewiring, random_tree
from gamebooks.palette import BOOKS, DECISION, ENDING, INK, LINK, MERGE, OTHERS, PAGE, PALE, SOFT, SWAP, TREE

FIGURES.mkdir(parents=True, exist_ok=True)
books = load_books()
out = str(FIGURES / "fig1_overview")

plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 7.5, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .7,
    "xtick.major.width": .7, "ytick.major.width": .7, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "overview"})
W, H = 183, 196                                   # millimetres
fig = plt.figure(figsize=(W / 25.4, H / 25.4))
bg = fig.add_axes([0, 0, 1, 1]); bg.set(xlim=(0, W), ylim=(H, 0)); bg.axis("off")      # y grows downwards
text = lambda x, y, s, **k: bg.text(x, y, s.replace("  ", "\u00a0\u00a0"), **{"va": "center", "color": INK, **k})
def axes(x, y, w, h, **k): return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H], **k)
def box(x, y, w, h, fc="white", ec=PAGE, lw=.8, r=1.2, **k): bg.add_patch(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f"round,pad={r}", fc=fc, ec=ec, lw=lw, **k))
def arrow(a, b, c=SOFT, lw=1.1): bg.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, color=c, lw=lw, shrinkA=0, shrinkB=0))
def panel(x, y, l, t): text(x, y, l, fontsize=11, weight="bold"); text(x + 5.5, y, t, fontsize=9.5, weight="bold")

seen = set()
def tag(group, *axes_names):
    """Names what has been drawn since the last call: loose elements as group/..., new axes by their own names."""
    for i, a in enumerate([a for a in bg.get_children() if a not in seen and (a in bg.texts or a in bg.patches or a in bg.lines or a in bg.artists or a is bg.get_legend())]):
        seen.add(a); a.set_gid(f"{group}/{a.get_gid() or type(a).__name__.lower().replace('fancybboxpatch', 'box').replace('fancyarrowpatch', 'arrow').replace('line2d', 'line') + f'-{i + 1}'}")
    for a, n in zip([a for a in fig.axes if a is not bg and a not in seen], axes_names, strict=True): seen.add(a); a.set_gid(f"{group.split('/')[0]}/{n}")

# ---------- networks ----------
def layout(net, s):
    """Radial layout: distance from the centre = links from the start; angle = order of the endings in a shortest-path tree."""
    dist = distances(net, s); kids, parent = {u: [] for u in net}, {}
    for v in sorted(net):
        if v != s:
            parent[v] = min(u for u in net if v in net[u] and dist[u] == dist[v] - 1); kids[parent[v]].append(v)
    leaves, ang = [], {}
    def walk(u):
        for v in kids[u]: walk(v)
        if not kids[u]: leaves.append(u)
    walk(s); step = 2 * np.pi / len(leaves)
    for i, u in enumerate(leaves): ang[u] = i * step
    for u in sorted(net, key=lambda u: -dist[u]):
        if kids[u]: ang[u] = np.mean([ang[v] for v in kids[u]])
    return ang, dist, parent
def draw(ax, net, s, ang=None, rmax=None, size=9, route=(), numbers=(), rings=False, changed=(), spin=0.0):
    a, dist, parent = layout(net, s); a = ang or a
    P = {u: (dist[u] * np.cos(np.pi / 2 - a[u] + spin), dist[u] * np.sin(np.pi / 2 - a[u] + spin)) for u in net}
    m = (rmax or 0) + .45; xy = np.array(list(P.values())); mid = (xy.max(0) + xy.min(0)) / 2; half = (xy.max(0) - xy.min(0)).max() / 2 + .5
    if rmax: mid, half = (0, 0), m
    ax.set(xlim=(mid[0] - half, mid[0] + half), ylim=(mid[1] - half, mid[1] + half), aspect="equal"); ax.axis("off")
    if rings: [ax.add_patch(plt.Circle((0, 0), r, fc="none", ec="#BDBDBD", lw=.6, zorder=0)) for r in (5, 10)]
    path = set(zip(route, route[1:]))
    for u in net:
        for v in net[u]:
            if parent.get(v) != u: ax.annotate("", P[v], P[u], arrowprops=dict(arrowstyle="-", ls=(0, (2.2, 1.2)), color=MERGE, lw=1.3, connectionstyle="arc3,rad=.18"), zorder=2).set_gid(f"reunion-{u}-{v}")
            else: ax.plot(*zip(P[u], P[v]), color=INK if (u, v) in path else SWAP if (u, v) in changed else LINK, lw=2 if (u, v) in path else 1.5 if (u, v) in changed else .8, zorder=2 if (u, v) in path else 1, solid_capstyle="round", gid=f"link-{u}-{v}")
    for u in net:
        k = len(net[u]); c, mk, z = (DECISION, "o", size) if k > 1 else (ENDING, "s", size) if k == 0 else (PAGE, "o", size * .4)
        ax.scatter(*P[u], s=z, c=c, marker=mk, lw=.3, ec="white", zorder=3, gid=f"{'decision' if k > 1 else 'ending' if k == 0 else 'page'}-{u}")
    for u in numbers:
        ax.scatter(*P[u], s=62, c=DECISION, lw=.6, ec="white", zorder=4, gid=f"numbered-{u}"); ax.text(*P[u], str(u), color="white", ha="center", va="center_baseline", fontsize=7, weight="bold", zorder=5, gid=f"number-{u}")
    return P

EX = "01"                                          # The Cave of Time: not one of the ten books of the human check
net, s = Networks(books).get(EX); dec, f = contract(net, s); m = pd.read_csv(RESULTS / "measures_A.csv", dtype={"book": str}).set_index("book")
c = m.loc[EX]; dpr = lambda d, g: decision_measures(d, g)["decisions_per_reading"]
pages_route = [2, 3, 4, 8, 9, 18, 19, 29, 53]; dec_route = [3, 4, 9, 19, 29, 53]
assert all(v in net[u] for u, v in zip(pages_route, pages_route[1:])) and all(v in dec[u] for u, v in zip(dec_route, dec_route[1:]))

# ---------- a ----------
panel(2, 4, "a", "From printed pages to a network"); text(181, 4, "Example: The Cave of Time (Edward Packard, 1979)", ha="right", color=SOFT, style="italic")
for x, n, t in ((2, 1, "Read the pages"), (50, 2, "Page network"), (122, 3, "Decision network")): text(x, 11, f"{n}  {t}", weight="bold", fontsize=8)
tag("panel-a/titles")
# schematic page
bg.add_patch(Rectangle((5.2, 17.2), 32, 42, fc="#E4E1DA", ec="none")); bg.add_patch(Rectangle((4, 16), 32, 42, fc="white", ec=SOFT, lw=.8))
for i, w in enumerate((26, 26, 24, 26, 25, 26, 15)): bg.plot([7, 7 + w], [21 + 2.3 * i] * 2, color="#CFCFCF", lw=1.6, solid_capstyle="butt")
for y, o, p in ((38.2, "Go home", 4), (45.8, "Wait for dawn", 5)):
    box(6, y, 28, 6.6, fc="#E3EFF7", ec=DECISION); text(7.3, y + 2.1, o); text(7.3, y + 4.8, f"turn to page {p}", color=DECISION, weight="bold", fontsize=7)
text(20, 55.3, "3", ha="center", weight="bold")
text(4, 62.8, "Each printed reference\nbecomes a link", color=SOFT, va="top", linespacing=1.25)
tag("panel-a/schematic-page")
arrow((39.5, 38), (47.5, 38)); arrow((110.5, 38), (118.5, 38))
text(114.5, 33.4, "remove", ha="center", color=SOFT, fontsize=7); text(114.5, 42.6, "one-exit\npages", ha="center", color=SOFT, fontsize=7)
a1, a2 = axes(50, 13.5, 58, 58), axes(121, 13.5, 58, 58)
ang = layout(net, s)[0]; draw(a1, net, s, ang, size=9, route=pages_route, numbers=(3, 4, 5)); draw(a2, dec, f, ang, size=13, route=dec_route, numbers=(3, 4, 5))
tag("panel-a/arrows", "page-network", "decision-network")
text(79, 73.5, f"{int(c.pages)} pages, {int(c.page_links)} links", ha="center"); text(150, 73.5, f"{int(c.decisions)} decisions, {int(c.endings)} endings", ha="center")
hs = [Line2D([], [], marker="o", ls="", color=DECISION, ms=4.5), Line2D([], [], marker="s", ls="", color=ENDING, ms=4.2), Line2D([], [], marker="o", ls="", color=PAGE, ms=2.8), Line2D([], [], color=MERGE, ls=(0, (2.2, 1.2)), lw=1.3), Line2D([], [], color=INK, lw=2)]
bg.legend(hs, ["Decision", "Ending", "Page with one exit", "Link beyond a tree", "One reading (9 pages, 5 decisions)"], loc="center", bbox_to_anchor=(W / 2, 79), bbox_transform=bg.transData, ncol=5, frameon=False, fontsize=7, handletextpad=.5, columnspacing=1.8)
tag("panel-a/legend")
# measures
text(2, 90.5, "4  Measure", weight="bold", fontsize=8)
for i, (t, v, d) in enumerate((("Size", f"{int(c.pages)} · {int(c.decisions)} · {int(c.endings)}", "pages, decisions, endings"), ("Reconvergence", f"{100 * c.reconverging_options:.1f}%", "links beyond a tree, per option"),
        ("Depth", f"{int(c.depth_first_ending)}", "decisions to the first ending"), ("Random reading", f"{c.decisions_per_reading:.1f}", "decisions expected per reading"))):
    x = 21 + 40.5 * i; box(x, 84, 38.5, 13, fc=PALE, ec="none"); text(x + 2, 87.3, t, weight="bold"); text(x + 36.5, 87.3, v, ha="right", weight="bold", fontsize=8); text(x + 2, 93, d, color=SOFT, fontsize=7)
tag("panel-a/measures")
bg.plot([0, W], [101.5] * 2, color="#CCCCCC", lw=.7); bg.plot([92.5] * 2, [103.5, H - 1], color="#CCCCCC", lw=.7)

tag("dividers")

# ---------- b ----------
panel(2, 106.5, "b", "Design or chance?")
text(2, 113, "1  Rebuild each book at random, 500 times per model", weight="bold", fontsize=8)
def typical(draws):                                # the replicate with the median length of reading
    v = np.array([dpr(*d) for d in draws]); return draws[int(np.argsort(v)[len(v) // 2])]
rng = random.Random(f"{EX}_A:arbol"); tree = typical([random_tree(dec, rng) for _ in range(500)])
ch = Rewiring(net, s, random.Random(f"{EX}_A:estricto"), True, True); n = len(ch.links); ch.advance(40 * n)
swap = typical([contract(ch.advance(4 * n), s) for _ in range(500)])
new = {(u, v) for u in swap[0] for v in swap[0][u] if v not in dec.get(u, ())}
rmax = max(max(distances(*d).values()) for d in ((dec, f), tree, swap))
for x, d, t, sub, k in ((2, (dec, f), "The book", "as printed", {}), (32, tree, "Random trees", "same decisions,\nnew arrangement", {}), (62, swap, "Swapped links", "same pages, links\nexchanged (ochre)", {"changed": new})):
    draw(axes(x, 119, 28, 28), *d, rmax=rmax, size=5.5, rings=True, **k); text(x + 14, 117.5, t, ha="center", weight="bold"); text(x + 14, 148.3, sub, ha="center", va="top", color=SOFT, fontsize=7, linespacing=1.2)
text(2, 160.5, "2  Compare the mean of the 90 books", weight="bold", fontsize=8)
stored = [np.load(RESULTS / "null_replicates" / f"{k}_A.npz") for k in corpus(books)[0]]     # written by step 3
q = pd.DataFrame({k: np.mean([z[f"{k}|decisions_per_reading"] for z in stored], axis=0) for k in ("tree", "strict")})
ax = axes(12, 165, 76, 20.5); lo, obs = 3.4, m.decisions_per_reading[books.index[books.corpus == "main"]].mean(); b = np.arange(lo, 3.9, .0125)
ax.hist(q.tree, b, color=TREE); ax.hist(q.strict, b, color="white", ec=SWAP, lw=.7, hatch="//////"); top = ax.get_ylim()[1]; ax.set_ylim(0, top * 1.28)
ax.axvline(obs, color=BOOKS, lw=2); ax.text(obs - .006, top * 1.17, "90 books", weight="bold", ha="right", va="center")
ax.text(q.tree.mean(), top * 1.17, "Growing trees", ha="center", va="center", color=TREE); ax.text(q.strict.mean() - .012, top * 1.17, "Strict swaps", ha="center", va="center", color="#7F5310")
ax.set(xlim=(lo, 3.9), xlabel="Decisions per random reading", ylabel="Replicates"); ax.set_yticks([0, 50, 100])

tag("panel-b/labels", "network-book", "network-random-tree", "network-swapped-links", "histogram")

# ---------- c ----------
panel(95, 106.5, "c", "Comparisons")
text(95, 113, "1  With other collections", weight="bold", fontsize=8); text(95, 119, "90 books", weight="bold", color=INK); text(95, 123, "against 622 works\nfrom 94 collections", va="top", color=SOFT, linespacing=1.25)
ax = axes(140, 112, 40, 17); e = m.endings; g = np.arange(0, 61, 5)
for cc, kw in (("comparison", dict(color=OTHERS)), ("main", dict(histtype="step", color=INK, lw=1.6))):
    v = e[books.index[books.corpus == cc]].clip(upper=59.9); ax.hist(v, g, weights=np.full(len(v), 100 / len(v)), **kw)
ax.set(xlim=(0, 60), xlabel="Endings per book", ylabel="Books (%)"); ax.set_xticks([0, 20, 40, 57.5], ["0", "20", "40", "≥55"])
text(95, 142, "2  By year and author", weight="bold", fontsize=8); text(95, 146.3, "Trend over time, overall\nand within each author", va="top", color=SOFT, linespacing=1.25)
ax = axes(140, 140, 40, 17); mb = books.index[(books.corpus == "main")]; y = pd.to_numeric(books.year[mb]); per = [(1976, 1983), (1984, 1986), (1987, 1990), (1991, 1996)]
for i, (p0, p1) in enumerate(per):
    v = m.decisions[mb][(y >= p0) & (y <= p1)]; ax.plot([i, i], v.quantile([.25, .75]), color=INK, lw=1.4); ax.plot(i, v.median(), "o", color=INK, ms=4.5)
ax.set(xlim=(-.5, 3.5), ylim=(0, 42), ylabel="Decisions"); ax.set_yticks([0, 20, 40]); ax.set_xticks(range(4), ["76–83", "84–86", "87–90", "91–96"]); ax.set_xlabel("Year of the original (1976–96)")
text(95, 170.5, "3  Recognise the series", weight="bold", fontsize=8); text(95, 174.8, "Ten families of models\nassign 344 books\nto 15 series", va="top", color=SOFT, linespacing=1.25)
r = pd.read_csv(RESULTS / "models_with_endings.csv"); r = r[r.model == "Extremely randomised trees"].set_index("features")
ax = axes(140, 168.5, 40, 17); best = "size, shape and types of ending"
for i, k in enumerate(("size", best)):
    ax.plot([100 * r.ci_low[k], 100 * r.ci_high[k]], [i, i], color=INK, lw=1.4); ax.plot(100 * r.balanced_accuracy[k], i, "o", color=INK, ms=4.5)
ax.axvline(100 / 15, color=SOFT, lw=.9, ls="--"); ax.text(100 / 15 + 2, -.62, "chance", color=SOFT, va="center", fontsize=7)
ax.set(xlim=(0, 100), ylim=(1.5, -.95), xlabel="Balanced accuracy (%)"); ax.set_yticks([0, 1], ["Size", "Size, shape,\nendings"]); ax.set_xticks([0, 50, 100])
tag("panel-c/labels", "chart-collections", "chart-years", "chart-recognition")

def tidy_svg(path):
    """Makes the SVG easy to edit: one layer per panel, named groups, real shapes in place of clones, Arial as first font."""
    S, X, I = "{http://www.w3.org/2000/svg}", "{http://www.w3.org/1999/xlink}", "{http://www.inkscape.org/namespaces/inkscape}"
    for p, u in (("", S), ("xlink", X), ("inkscape", I)): ET.register_namespace(p, u[1:-1])
    tree = ET.parse(path); root = tree.getroot(); up = {c: p for p in root.iter() for c in p}
    shapes = {e.get("id"): e for d in root.iter(S + "defs") for e in d if e.get("id")}
    for use in list(root.iter(S + "use")):            # clones -> independent shapes
        src = shapes[use.get(X + "href")[1:]]; e = ET.Element(src.tag, {k: v for k, v in src.attrib.items() if k != "id"})
        e.set("style", "; ".join(x for x in (src.get("style"), use.get("style")) if x)); e.set("transform", f"translate({use.get('x', 0)} {use.get('y', 0)})")
        p = up[use]; p.insert(list(p).index(use), e); p.remove(use)
    used = set(re.findall(r"url\(#([^)]+)\)", ET.tostring(root, encoding="unicode")))
    up = {c: p for p in root.iter() for c in p}
    for d in list(root.iter(S + "defs")):
        for e in list(d):
            if e.tag != S + "style" and e.get("id") not in used: d.remove(e)
        if not len(d): up[d].remove(d)
    body = next(g for g in root if g.tag == S + "g"); layers = {}
    def group(name):                                   # nested groups, created when first needed
        if name not in layers:
            parent, _, leaf = name.rpartition("/"); g = ET.SubElement(group(parent) if parent else body, S + "g", {"id": name.replace("/", "_"), I + "label": leaf})
            if not parent: g.set(I + "groupmode", "layer")
            layers[name] = g
        return layers[name]
    up = {c: p for p in root.iter() for c in p}
    named = [e for e in root.iter(S + "g") if (e.get("id") or "").split("/")[0] in ("panel-a", "panel-b", "panel-c", "dividers")]
    for n in ("dividers", "panel-a", "panel-b", "panel-c"): group(n)
    for e in named:
        name = e.get("id"); parent, _, leaf = name.rpartition("/"); up[e].remove(e); e.set("id", name.replace("/", "_")); e.set(I + "label", leaf)
        for x in e.iter(S + "g"):
            if x is not e and x.get("id"): x.set(I + "label", x.get("id")); x.set("id", f"{name.replace('/', '_')}_{x.get('id')}")
        group(parent).append(e)
    for g in list(body):                               # what is left of the empty background
        if g.get("id") not in layers: body.remove(g)
    for g in list(body): root.append(g)                # panels at the top level, so that editors show them as layers
    root.remove(body)
    for e in root.iter():
        if e.get("style"): e.set("style", e.get("style").replace("'Liberation Sans', 'DejaVu Sans'", "Arial, 'Liberation Sans', Helvetica, sans-serif"))
    ids = [e.get("id") for e in root.iter() if e.get("id")]; assert len(ids) == len(set(ids)), "repeated ids"
    tree.write(path, encoding="utf-8", xml_declaration=True)

if __name__ == "__main__":
    [a.set_clip_on(False) for a in fig.findobj() if hasattr(a, "set_clip_on")]     # no clipping masks in the vector files
    fig.savefig(out + ".png", dpi=600); fig.savefig(out + ".pdf"); fig.savefig(out + ".svg"); tidy_svg(out + ".svg")
