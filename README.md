# The network structure of first-generation gamebooks: data and code

This repository reproduces the analyses of the article *The network structure of first-generation gamebooks* (working draft, December 2026), starting from the networks of the books. It covers Tables 2 to 9, Figures 1 to 6 and the figures quoted in the text of Sections 4 and 5.

Each book is a directed network: a node is a page, an arc is a printed reference ("turn to page 14") or a continuation. The main corpus is the 90 titles of *Elige tu propia aventura* (Timun Mas), the Spanish edition of *Choose Your Own Adventure*. They are compared with random networks and with 622 works from other collections.

## Quick start

Python 3.12 or later.

```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py
```

The first step needs a connection, because it downloads 238 networks from their original source (see [Data](#data)). The whole run takes about 45 minutes on four cores. Results go to `results/` and figures to `results/figures/`. The last step prints how many of the numbers in the article are reproduced and lists any that are not.

`python run_all.py 8` starts at step 8. Each step can also be run on its own.

## Steps

| Script in `analysis/` | What it does | In the article | Time |
|---|---|---|---|
| `01_fetch_gallery.py` | Downloads and converts the 238 gallery networks | Section 2 | 6 s |
| `02_measures.py` | Measures of the 743 networks | Sections 3.3 and 4.1 | 28 s |
| `03_null_replicates.py` | 500 random networks per book and null model | Section 3.4 | 4 min |
| `04_null_models.py` | The 90 books against the null models | Table 2 | 1 s |
| `05_collections.py` | The 90 books against the other collections | Table 3, Section 4.3 | 31 s |
| `06_year_author.py` | Year, author and comparison with Adams et al. (2019) | Tables 4 and 5, Sections 4.4 to 4.6 | 2 s |
| `07_checks_and_endings.py` | Consistency between editions, Kontopoulou et al. (2012), distance to bad and good endings | Sections 3.2, 4.6 and 4.7 | 2 s |
| `08_groups.py` | Structural groups | Table 6, Section 5.1 | 19 s |
| `09_recognition.py` | Recognition of collections with a random forest | Table 7 | 4 min |
| `10_models.py` | Ten families of models, nested cross-validation | Table 8 | 28 min |
| `11_shapley.py` | Shapley values of the sets of measures | Table 9 | 6 min |
| `12_figures.py` | Figures | Figures 1 to 6 | 5 s |
| `13_check_article.py` | Compares the results with the printed numbers | | 1 s |

Steps 8, 10 and 11 accept `--choice-only`, which repeats them without the 16 works that also rely on dice, combat, points or frequent chance. `run_all.py` runs both versions; the times above add them together. The functions are in `gamebooks/`, and `python -m pytest` checks the measures on small networks worked out by hand (it needs `pip install pytest`).

Table 1 is not reproduced. It compares the networks with other readings of the books, which are not part of this repository.

## Data

All files are UTF-8 CSV.

| File in `data/` | Contents |
|---|---|
| `books.csv` | One row per network (743): title, original title, author, year of the original, collection, part of the corpus, first page, source of the network |
| `collections.csv` | Names of the collections and their relation to the original series |
| `pages.csv` | Pages of the 505 networks that we read; `ending` is 1 where a reading ends |
| `links.csv` | Links of those networks |
| `endings.csv` | Type and valence of the coded endings |
| `gallery_index.csv` | File and SHA-256 of each network taken from the Transverse Reading Gallery |

Details that matter when using them:

- **`books.csv`.** `corpus` is `main` (90), `comparison` (622) or `duplicate` (31 other editions of a work already counted; `duplicate_of` says which). `beyond_choice` marks the 16 works mentioned above.
- **`links.csv`.** Where a book prints a wrong page number there are two rows: `misprint` is `printed` for the wrong link, which the analysis ignores, and `corrected` for the right one. `inferred` marks links deduced by the readers of the book.
- **Endings with a way out.** Some endings also print a link, such as an invitation to try again. The main analysis (option A) stops the reading there; option B keeps the link.
- **`endings.csv`.** Types are death, trapped, failure, return (home or to safety), success, new life and open. `single_reading` marks endings singled out as coded in only one reading. `coding_pass` 2 marks 69 endings coded later from the page images; the article uses them in Section 5 but not in Section 4.7.

The networks were read mostly by machine (OCR and large language models, with partial checks), and their error against human transcription has not been measured yet. See Section 3.2 of the article.

### Networks that are not included

238 of the comparison networks were coded by the [Transverse Reading Gallery](https://jeremydouglass.github.io/transverse-gallery/), directed by Jeremy Douglass. Its repository states no licence, so its files are not copied here. `01_fetch_gallery.py` takes them from [the source](https://github.com/jeremydouglass/transverse-gallery) at commit `e7e38e4`, checks that they are the versions used in the article and writes them to `data/gallery/`, which git ignores. If you use those networks, cite the gallery.

The repository contains no text or images from any book.

## Reproducibility

All random numbers have fixed seeds. The results up to step 8 should be the same on any computer. Steps 9 to 11 train models whose results depend on the version of scikit-learn: `requirements.txt` fixes 1.8.0, and from 1.9 on some values of Table 9 move by a few tenths of a point.

`13_check_article.py` compares 573 printed numbers with the results. In a clean run (Linux, Python 3.13, 22 December 2026) all of them agree.
