"""Step 7. Consistency between editions (Section 3.2), Kontopoulou et al. (Section 4.6) and distance to endings (Section 4.7)."""
import collections
import heapq

import networkx as nx
import numpy as np
import pandas as pd

import _path  # noqa: F401
from gamebooks.data import DATA, GALLERY, RESULTS, SEED, Networks, corpus, load_books, read_table, save
from gamebooks.measures import reading_lengths
from gamebooks.network import distances

books = load_books()
networks = Networks(books)
main, others = corpus(books)
gallery = books.network_source == "gallery"
A = read_table(RESULTS / "measures_A.csv").set_index("book")

# ---------- works that survive in more than one edition ----------
OTHER_TEXT = {"AI09", "JP01", "AR02", "TM05"}    # same title, different text
MEASURES = ["pages", "decisions", "endings", "options_per_decision", "ending_share", "reconverging_options", "share_in_loops",
            "depth_first_ending", "depth_mean", "depth_max", "decisions_per_reading", "likeliest_ending"]


def decision_graph(book):
    """Decision network for isomorphism; the first page is never contracted."""
    net, start = networks.get(book)
    g = nx.DiGraph([(u, v) for u in net for v in net[u]])
    g.add_node(start)
    changed = True
    while changed:
        changed = False
        for n in list(g):
            if g.out_degree(n) == 1 and n != start:
                q = next(iter(g.succ[n]))
                g.add_edges_from([(p, q) for p in list(g.pred[n]) if p != q])
                g.remove_node(n)
                changed = True
    return g


rows = []
for book, twin in books.duplicate_of[books.duplicate_of != ""].items():
    mine, other = ({(u, v) for u, w in networks.get(b)[0].items() for v in w} for b in (book, twin))
    same_pages = len(mine & other) / len(mine | other) > .9
    kind = ("different text" if book in OTHER_TEXT else "no decisions" if A.decisions[book] == 0
            else "same page numbers" if same_pages else "other page numbers")
    rows.append(dict(book=book, twin=twin, kind=kind, links=len(mine), links_twin=len(other),
                     same_decision_network=nx.is_isomorphic(decision_graph(book), decision_graph(twin))))
pairs = pd.DataFrame(rows)
save(pairs, "editions_pairs.csv", index=False)
usable = pairs[pairs.kind.isin(["same page numbers", "other page numbers"])]
works = collections.defaultdict(set)
for b, t in zip(usable.book, usable.twin):
    works[t] |= {b, t}
read_by_us = [b for b in main + others if A.decisions[b] > 0 and not gallery[b]]
rows = []
for m in MEASURES:
    v = A[m].astype(float)
    if m == "decisions_per_reading":
        v = np.log(v.where(v > 0))
    editions = [v[sorted(w)].values for w in works.values()]
    within = sum(((e - e.mean()) ** 2).sum() for e in editions) / sum(len(e) - 1 for e in editions)
    diff = np.array([abs(v[b] - v[t]) for b, t in zip(usable.book, usable.twin)])
    rows.append(dict(measure=m, pairs=len(usable), works=len(works), equal_pairs=int((diff < 1e-9).sum()), largest_difference=diff.max(),
                     reliability=1 - within / v[read_by_us].dropna().var()))
save(pd.DataFrame(rows), "editions_reliability.csv", index=False)

# ---------- Kontopoulou, Predari and Gallopoulos (2012), Tables 3 to 5 ----------
KONTOPOULOU = [("The Abominable Snowman", 91, 93, 28, "36", ["04", "RBA03", "TM01"]), ("House of Danger", 91, 90, 20, "20", ["SM03", "TM06"]),
               ("Mystery of the Maya", 113, 116, 39, "106", ["AR02", "TM05", "AI11"]), ("Journey Under the Sea", 101, 109, 42, ">202", ["26", "RBA01", "TM02"]),
               ("Space and Beyond", 115, 119, 43, ">98", ["09", "AI01", "RBA02", "SM02", "TM03"]), ("The Lost Jewels of Nabooti", 110, 114, 38, ">92", ["02", "TM04"])]
rows = []
for title, pages, links, endings, paths, ours in KONTOPOULOU:
    rows.append(dict(work=title, source="Kontopoulou et al. (2012)", pages=pages, links=links, endings=endings, paths=paths))
    for b in ours:
        net, start = networks.get(b)
        rows.append(dict(work=title, source=b, pages=len(net), links=sum(map(len, net.values())), endings=sum(not v for v in net.values()),
                         paths=len(reading_lengths(net, start)), has_loops=A.share_in_loops[b] > 0))
save(pd.DataFrame(rows), "kontopoulou_2012.csv", index=False)

# ---------- distance from the start to bad and good endings ----------
# Only the first coding pass, as in the article; the gallery networks carry the marks of their own coders.
coded = read_table(DATA / "endings.csv")
coded = pd.concat([coded[coded.coding_pass == 1], read_table(GALLERY / "pages.csv")])
valence = {b: dict(zip(g.page, g.valence)) for b, g in coded.groupby("book")}


def decisions_to(net, start):
    """Fewest decisions from the start to each page (Dijkstra; a page with one exit costs nothing)."""
    queue, done = [(0, start)], {}
    while queue:
        d, u = heapq.heappop(queue)
        if u not in done:
            done[u] = d
            for v in net[u]:
                if v not in done:
                    heapq.heappush(queue, (d + (len(net[u]) > 1), v))
    return done


rows = []
for b in main + others:
    if b not in valence:
        continue
    net, start = networks.get(b)
    steps = {"pages": distances(net, start), "decisions": decisions_to(net, start)}
    row = dict(book=b, collection=books.collection[b], group="main" if books.corpus[b] == "main" else "gallery" if gallery[b] else "other collections")
    for unit, d in steps.items():
        bad, good = (np.array([d[u] for u in d if not net[u] and valence[b].get(u) == v]) for v in ("bad", "good"))
        row |= dict(bad=len(bad), good=len(good))
        if len(bad) and len(good):
            row |= {f"{unit}_bad": bad.mean(), f"{unit}_good": good.mean(),
                    f"{unit}_p_bad_first": (bad[:, None] < good).mean() + .5 * (bad[:, None] == good).mean()}
    if row["bad"] and row["good"]:
        rows.append(row)
table = pd.DataFrame(rows)
save(table, "ending_distance_books.csv", index=False)

rng = np.random.default_rng(SEED)
rows = []
for group in ("main", "other collections", "gallery"):
    t = table[(table.group == group) & (table.bad >= 3) & (table.good >= 3)]
    by_col = [np.flatnonzero(t.collection.values == c) for c in sorted(set(t.collection))]
    boot = [rng.integers(0, len(t), len(t)) if group == "main" else
            np.concatenate([rng.choice(by_col[k], len(by_col[k])) for k in rng.integers(0, len(by_col), len(by_col))]) for _ in range(5000)]
    for unit in ("pages", "decisions"):
        diff, prob = (t[f"{unit}_bad"] - t[f"{unit}_good"]).values, t[f"{unit}_p_bad_first"].values
        low, high = np.percentile([diff[i].mean() for i in boot], [2.5, 97.5])
        rows.append(dict(group=group, unit=unit, books=len(t), bad=t[f"{unit}_bad"].mean(), good=t[f"{unit}_good"].mean(), difference=diff.mean(),
                         ci_low=low, ci_high=high, p_bad_first=prob.mean(), books_bad_first=int((diff < 0).sum())))
save(pd.DataFrame(rows), "ending_distance.csv", index=False)
