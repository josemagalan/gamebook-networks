"""Step 2. Every measure of the 743 networks.

Writes measures_A.csv (an ending stops the reading; main analysis) and measures_B.csv (its printed way out is kept).
"""
import pandas as pd

import _path  # noqa: F401
from gamebooks.data import Networks, load_books, save
from gamebooks.measures import book_measures

books = load_books()
networks = Networks(books)
for option, keep in (("A", False), ("B", True)):
    table = pd.DataFrame({b: book_measures(*networks.get(b, keep)) for b in books.index}).T
    save(table, f"measures_{option}.csv", index_label="book")
print("measures of", len(books), "networks")
