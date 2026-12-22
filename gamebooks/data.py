"""Paths and loading of the data tables."""
import os
from pathlib import Path

import pandas as pd

from .network import prune

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
GALLERY = DATA / "gallery"                       # written by analysis/01_fetch_gallery.py, not in the repository
RESULTS = Path(os.environ.get("GAMEBOOKS_RESULTS", ROOT / "results"))
FIGURES = RESULTS / "figures"

SEED = 20261222                                  # used by every step that draws random numbers


def read_table(path, **kwargs):
    return pd.read_csv(path, dtype={"book": str}, **kwargs)


def load_books():
    """One row per network, indexed by book code, in the order used throughout the analysis."""
    return read_table(DATA / "books.csv", keep_default_na=False).assign(
        year=lambda d: pd.to_numeric(d.year, errors="coerce")
    ).set_index("book")


def load_collections():
    return pd.read_csv(DATA / "collections.csv", keep_default_na=False).set_index("collection")


def corpus(books):
    """Codes of the 90 main books and of the 622 comparison works."""
    return list(books.index[books.corpus == "main"]), list(books.index[books.corpus == "comparison"])


class Networks:
    """All page networks. `get(book)` returns the network that a reader can reach from the first page.

    keep_ending_links=False (option A) stops the reading at an ending even if the page prints a way out;
    keep_ending_links=True (option B) keeps that link.
    """

    def __init__(self, books):
        if not (GALLERY / "links.csv").exists():
            raise SystemExit("The gallery networks are missing. Run: python analysis/01_fetch_gallery.py")
        self.start = books.start_page.astype(int).to_dict()
        pages = pd.concat([read_table(d / "pages.csv", keep_default_na=False) for d in (DATA, GALLERY)])
        links = pd.concat([read_table(d / "links.csv", keep_default_na=False) for d in (DATA, GALLERY)])
        self.pages = dict(list(pages.groupby("book", sort=False)))
        # where the book prints a wrong page number, the corrected link is used and the printed one is ignored
        self.links = dict(list(links[links.misprint != "printed"].groupby("book", sort=False)))

    def endings(self, book):
        p = self.pages[book]
        return set(p.page[p.ending == 1].tolist())

    def get(self, book, keep_ending_links=False):
        endings = self.endings(book)
        links = {}
        for u, v in zip(self.links[book].source.tolist(), self.links[book].target.tolist()):
            if u != v and (keep_ending_links or u not in endings):
                links.setdefault(u, set()).add(v)
        return prune(links, self.start[book]), self.start[book]


def save(table, name, **kwargs):
    path = RESULTS / name
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, float_format="%.6g", **kwargs)
