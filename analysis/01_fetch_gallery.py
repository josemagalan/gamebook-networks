"""Step 1. Downloads the 238 networks coded by the Transverse Reading Gallery and converts them.

The gallery (directed by Jeremy Douglass) publishes its link lists on GitHub without a licence, so they are not
copied in this repository. This script takes them from the original source, at a fixed commit, checks
that each file is the one used in the article, and writes data/gallery/pages.csv and data/gallery/links.csv.

Usage: python analysis/01_fetch_gallery.py [FOLDER_WITH_EDGE_FILES]
With a folder (for example assets/gamebooks/edges in a clone of the gallery) nothing is downloaded.
"""
import hashlib
import re
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

import _path  # noqa: F401
from gamebooks.data import DATA, GALLERY

COMMIT = "e7e38e4a296aca6810c86a3dac10ce53abbb9098"
URL = f"https://raw.githubusercontent.com/jeremydouglass/transverse-gallery/{COMMIT}/assets/gamebooks/edges/"
ENDING = re.compile(r"E|WIN|E-[A-Z]+|END|THE END")
VALENCE = {"E-BAD": "bad", "E-GOOD": "good", "WIN": "good"}


def fetch(name):
    with urllib.request.urlopen(URL + urllib.parse.quote(name), timeout=60) as r:
        return r.read()


def parse(text, book):
    """A gallery file has four columns: source, target, label and comment. An empty source repeats the last one."""
    exits, endings, pages, last = {}, {}, set(), ""
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        source, target, label, comment = [x.strip() for x in (line.split("\t") + [""] * 4)[:4]]
        source = last = source or last
        if not source.isdigit():
            continue
        if book == "WW19" and source == "0":     # two links marked as outside the story
            continue
        if book == "WW07" and source == "94":    # the ending mark in this row belongs to page 93, one row above
            comment = ""
        u = int(source)
        pages.add(u)
        if book == "WW07" and u == 93:
            endings[u] = "E-BAD"
        for x in (target, label, comment):
            x = x.replace("GPOOD", "GOOD")
            if ENDING.fullmatch(x):
                endings[u] = x
        if target.isdigit():
            v = int(target)
            pages.add(v)
            if v != u and v not in exits.setdefault(u, []):
                exits[u].append(v)
    return pages, exits, endings


def main():
    index = pd.read_csv(DATA / "gallery_index.csv", dtype=str)
    if len(sys.argv) > 1:
        raw = [(Path(sys.argv[1]) / f).read_bytes() for f in index.file]
    else:
        with ThreadPoolExecutor(8) as pool:
            raw = list(pool.map(fetch, index.file))
    pages, links = [], []
    for book, file, sha, content in zip(index.book, index.file, index.sha256, raw):
        if hashlib.sha256(content).hexdigest() != sha:
            raise SystemExit(f"{file} is not the version used in the article")
        found, exits, endings = parse(content.decode("utf-8-sig", "replace"), book)
        pages += [(book, p, int(p in endings), VALENCE.get(endings.get(p), "")) for p in sorted(found)]
        links += [(book, u, v, "") for u in sorted(exits) for v in exits[u]]
    GALLERY.mkdir(exist_ok=True)
    pd.DataFrame(pages, columns=["book", "page", "ending", "valence"]).to_csv(GALLERY / "pages.csv", index=False)
    pd.DataFrame(links, columns=["book", "source", "target", "misprint"]).to_csv(GALLERY / "links.csv", index=False)
    print(f"{len(index)} networks, {len(pages)} pages, {len(links)} links")


if __name__ == "__main__":
    main()
