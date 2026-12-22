"""Step 13. Compares the results with the numbers printed in the article.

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
    count("2", "comparison works", len(others), 622)
    count("2", "comparison works read by us", int((books.network_source[others] == "own").sum()), 384)
    count("2", "collections and small sets", books.collection[others].nunique(), 94)
    count("4.1", "books whose page network is a tree", int((a.reconverging_options == 0).sum()), 35)
    count("4.1", "books without loops", int((a.share_in_loops == 0).sum()), 78)
    count("4.1", "books with a bottleneck", int((a.bottlenecks > 0).sum()), 0)
    count("4.1", "books without a partial bottleneck", int((a.partial_bottleneck == 0).sum()), 45)
    count("4.1", "books with half or more endings behind one node", int((a.partial_bottleneck >= .5).sum()), 14)
    count("4.1", "books with shortcuts", int((a.triad_030T > 0).sum()), 22)
    count("4.1", "shortcuts in all the books", int(a.triad_030T.sum()), 42)
    count("4.1", "shortcuts in Who Killed Harlowe Thrombey?", int(a.triad_030T["05"]), 11)
    count("4.1", "median share of reconverging options (%)", round(100 * a.reconverging_options.median(), 1), 2.6)
    count("4.1", "mean share of reconverging options (%)", round(100 * a.reconverging_options.mean(), 1), 4.8)
    for k, v in (("triad_021C", 47.4), ("triad_021D", 24.1), ("triad_021U", 2.5), ("triads", 75)):
        count("4.1", f"mean {k}", round(a[k].mean(), 0 if v == 75 else 1), v)
    count("4.3", "comparison works with a bottleneck", int((c.bottlenecks > 0).sum()), 18)
    count("4.3", "of them, La Máquina del Tiempo (Timun Mas)", int((c.bottlenecks[books.collection[others] == "TT"] > 0).sum()), 17)
    count("6", "median share of pages that ask for a decision (%)", round(100 * (a.decision_pages / a.pages).median()), 22)
    count("6", "books in which half the pages or more do", int((a.decision_pages / a.pages >= .5).sum()), 0)

result = pd.concat([expected[["section", "quantity", "printed"]].assign(computed=computed, status=status), pd.DataFrame(extra)])
result.to_csv(RESULTS / "article_check.csv", index=False, float_format="%.6g")
print(result.status.value_counts().to_string())
off = result[result.status.isin(["last digit", "differs"])]
if len(off):
    print("\n" + off.to_string(index=False))
