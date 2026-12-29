# The network structure of first-generation gamebooks: data and code

This repository reproduces the analyses of the article *The network structure of first-generation gamebooks* (December 2026), starting from the networks of the books. It covers Tables 2 to 4, Figures 1 to 6, the numbers quoted in the text of Section 5, and the tables and figures of the supplement.

Each book is a directed network: a node is a page, an arc is a printed reference ("turn to page 14") or a continuation. The main corpus is the 90 titles of *Elige tu propia aventura* (Timun Mas), the Spanish edition of *Choose Your Own Adventure*. They are compared with random networks and with 622 works from other collections.

## Quick start

Python 3.12 or later.

```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py
```

The first step needs a connection, because it downloads 238 networks from their original source (see [Data](#data)). The whole run takes about an hour on four cores. Results go to `results/` and figures to `results/figures/`. The last step prints how many of the numbers in the article are reproduced and lists any that are not.

`python run_all.py 8` starts at step 8. Each step can also be run on its own.

## Steps

| Script in `analysis/` | What it does | In the article | Time |
|---|---|---|---|
| `01_fetch_gallery.py` | Downloads and converts the 238 gallery networks | Section 3.1 | 6 s |
| `02_measures.py` | Measures of the 743 networks | Sections 4.1 and 5.1 | 1 min |
| `03_null_replicates.py` | 500 random networks per book and null model | Section 4.2 | 5 min |
| `04_null_models.py` | The 90 books against the null models | Tables 2 and S2, Figure 3 | 1 s |
| `05_collections.py` | The 90 books against the other collections | Tables 3 and S5, Figure 4 | 31 s |
| `06_year_author.py` | Year, author and comparison with Adams et al. (2019) | Tables 4 and S4, Sections 5.1 and 5.4 | 2 s |
| `07_checks_and_endings.py` | Consistency between editions, Kontopoulou et al. (2012), distance to bad and good endings | Sections 3.3, 5.1 and 5.2 | 2 s |
| `08_trends_and_robustness.py` | Random networks by type of book, shape of the trend, trend inside each author, readings needed, missing endings, loops | Tables S3 to S7 | 1 min |
| `09_groups.py` | Structural groups | Section 5.5, Figure 6a, Table S8 | 19 s |
| `10_recognition.py` | Recognition of series with a random forest | Table S9 | 9 min |
| `11_models.py` | Ten families of models, nested cross-validation | Section 5.5, Figure 6b, Table S10 | 28 min |
| `12_shapley.py` | Shapley values of the sets of measures | Table S11 | 9 min |
| `13_figures.py` | Figures (PNG at 600 ppi and PDF) | Figures 3 to 6 and S1 to S3 | 20 s |
| `14_overview_figure.py` | Overview of the process (PNG, PDF and editable SVG) | Figure 1 | 10 s |
| `15_shapes_figure.py` | The shapes that the measures describe | Figure 2 | 2 s |
| `16_check_article.py` | Compares the results with the printed numbers | | 1 s |

Steps 9, 11 and 12 accept `--choice-only`, which repeats them without the 16 works that also rely on dice, combat, points or frequent chance. `run_all.py` runs both versions; the times above add them together. `supplement.py` writes the supplementary file (Word) from `results/`; it needs `pip install python-docx`. The functions are in `gamebooks/`, and `python -m pytest` checks the measures and the random trees on small networks worked out by hand (it needs `pip install pytest`).

In the recognition of series (steps 10 to 12) the class is the `series` column of `collections.csv`: a translated collection counts as its original. Missing values and extreme values are treated inside each training set.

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
- **`endings.csv`.** Types are death, trapped, failure, return (home or to safety), success, new life and open. `single_reading` marks endings added in later corrections and coded one by one, each in a single reading. The rest come from the main coding, where most endings also received a single coding. `coding_pass` 2 marks 69 endings coded later from the page images; the article uses them in Section 5.5 but not in the distances of Section 5.2.

The networks were read mostly by machine (OCR and large language models, with partial checks). Three of the authors transcribed ten books drawn at random without seeing the networks. Once disagreements were resolved, all 1,070 links matched, as did 194 of 195 endings. The check does not cover the networks from the gallery. See Section 3.3 of the article.

### Networks that are not included

238 of the comparison networks were coded by the [Transverse Reading Gallery](https://jeremydouglass.github.io/transverse-gallery/), directed by Jeremy Douglass. Its repository states no licence, so its files are not copied here. `01_fetch_gallery.py` takes them from [the source](https://github.com/jeremydouglass/transverse-gallery) at commit `e7e38e4`, checks that they are the versions used in the article and writes them to `data/gallery/`, which git ignores. If you use those networks, cite the gallery.

The repository contains no text or images from any book.

## Reproducibility

All random numbers have fixed seeds. The results up to step 9 should be the same on any computer. Steps 10 to 12 train models whose results depend on the version of scikit-learn: `requirements.txt` fixes 1.8.0, and from 1.9 on some values of the Shapley table move by a few tenths of a point.

`16_check_article.py` compares 343 numbers printed in the article with the results. On 29 December 2026 (Linux, Python 3.13) all of them agreed: every step had been run on 22 December, and steps 6, 8, 13 and 14 were run again after their code changed. The supplement is written directly from the results, so its numbers are not checked apart.

## Licence

The code is under the [MIT licence](LICENSE). The files in `data/` are under [Creative Commons Attribution 4.0 International](data/LICENSE) (CC BY 4.0). Neither covers the books themselves or the networks of the Transverse Reading Gallery, which are downloaded from their source.
