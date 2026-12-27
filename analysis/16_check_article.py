"""Step 16. Compares the results with the numbers printed in the article.

expected/article_values.csv lists each number, where it is printed and where it is computed. The comparison is
written to results/article_check.csv. A number agrees if it rounds to the printed value; "last digit" means that it
differs by one unit of the last digit printed, as models may do under other library versions.
"""
import numpy as np
import pandas as pd

import _path  # noqa: F401
from gamebooks.data import RESULTS, ROOT, corpus, load_books, read_table

expected = pd.read_csv(ROOT / "expected" / "article_values.csv", dtype={"printed": str})
tables, computed, status = {}, [], []
for e in expected.itertuples():
    if e.file not in tables:
        path = RESULTS / e.file
        tables[e.file] = pd.read_csv(path) if path.exists() else None
    t = tables[e.file]
    if t is None:
        computed.append(np.nan)
        status.append("not computed")
        continue
    rows = t.query(e.row)[e.column]
    if len(rows) != 1:
        raise SystemExit(f"{e.quantity}: {len(rows)} rows in {e.file} for {e.row}")
    value = float(rows.iloc[0]) * e.scale
    computed.append(value)
    unit = 10.0 ** -e.decimals
    gap = abs(value - float(e.printed)) / unit
    status.append("agrees" if gap <= .5 + 1e-6 else "last digit" if gap <= 1.5 else "differs")


def count(section, quantity, value, printed):
    """Numbers of the text that are simple counts over the books."""
    extra.append(dict(section=section, quantity=quantity, printed=str(printed), computed=value, status="agrees" if value == printed else "differs"))


extra = []
books = load_books()
main, others = corpus(books)
if (RESULTS / "measures_A.csv").exists():
    m = read_table(RESULTS / "measures_A.csv").set_index("book")
    a, c = m.loc[main], m.loc[others]
    count("3.1", "comparison works", len(others), 622)
    count("3.1", "comparison works read by us", int((books.network_source[others] == "own").sum()), 384)
    count("3.1", "collections and small sets", books.collection[others].nunique(), 94)
    count("5.1", "books whose page network is a tree", int((a.reconverging_options == 0).sum()), 35)
    count("5.1", "books without loops", int((a.share_in_loops == 0).sum()), 78)
    count("5.1", "books with a page where paths meet that every reading crosses", int((a.crossed_by_every_reading > 0).sum()), 4)
    count("5.1", "books with several of them", int((a.crossed_by_every_reading > 1).sum()), 1)
    lost = [b for b in main if a.decision_pages[b] > a.decisions[b]]
    count("5.1", "books where a page with options stops counting as a decision", len(lost), 16)
    count("5.1", "books without a partial bottleneck", int((a.partial_bottleneck == 0).sum()), 45)
    count("5.1", "books with half or more endings behind one node", int((a.partial_bottleneck >= .5).sum()), 14)
    count("5.1", "books with shortcuts", int((a.triad_030T > 0).sum()), 22)
    count("5.1", "shortcuts in all the books", int(a.triad_030T.sum()), 42)
    count("5.1", "shortcuts in Who Killed Harlowe Thrombey?", int(a.triad_030T["05"]), 11)
    count("5.1", "median share of reconverging options (%)", round(100 * a.reconverging_options.median(), 1), 2.6)
    count("5.1", "mean share of reconverging options (%)", round(100 * a.reconverging_options.mean(), 1), 4.8)
    loops = read_table(RESULTS / "loops_as_endings.csv")
    every = c.crossed_by_every_reading > 0
    machine = books.collection[others] == "TT"
    count("5.3", "comparison works with a page where paths meet that every reading crosses", int(every.sum()), 89)
    count("5.3", "works of La Máquina del Tiempo (Timun Mas)", int(machine.sum()), 25)
    count("5.3", "of them, with such a page", int(every[machine].sum()), 25)
    count("5.5", "works with more than 30% of nodes in loops", len(loops), 41)
    count("5.5", "of them, without loops if failures end the reading", int((loops.failures_as_endings == 0).sum()), 19)
    count("5.5", "of them, still above 30%", int((loops.failures_as_endings > .3).sum()), 11)
    pairs = np.sign(a.endings.values[:, None] - c.endings.values[None])
    count("5.3", "pairs where the book of the 90 has more endings (%)", round(100 * (pairs > 0).mean()), 74)
    count("5.3", "pairs where it has fewer (%)", round(100 * (pairs < 0).mean()), 24)

result = pd.concat([expected[["section", "quantity", "printed"]].assign(computed=computed, status=status), pd.DataFrame(extra)])
result.to_csv(RESULTS / "article_check.csv", index=False, float_format="%.6g")
print(result.status.value_counts().to_string())
off = result[result.status.isin(["last digit", "differs"])]
if len(off):
    print("\n" + off.to_string(index=False))
