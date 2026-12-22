"""Step 3. 500 random networks from each null model for each of the 90 main books.

By far the slowest part of the first half. One file per book in results/null_replicates/; books already done are skipped, so the step
can be stopped and resumed. Option B is computed only for the books in which it changes the network.

Usage: python analysis/03_null_replicates.py [PROCESSES]
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import _path  # noqa: F401
from gamebooks.data import RESULTS, Networks, corpus, load_books
from gamebooks.null_models import replicates

N = 500
OUT = RESULTS / "null_replicates"


def job(task):
    name, net, start = task
    path = OUT / f"{name}.npz"
    if path.exists():
        return
    values, kept = replicates(net, start, N, name)
    arrays = {f"{model}|{k}": np.array(v, float) for model, d in values.items() for k, v in d.items()}
    arrays |= {f"{model}|links_kept": np.array(v) for model, v in kept.items()}
    np.savez_compressed(OUT / f"{name}.tmp.npz", **arrays)
    os.replace(OUT / f"{name}.tmp.npz", path)
    print(name, flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    books = load_books()
    networks = Networks(books)
    tasks = []
    for b in corpus(books)[0]:
        a, with_exit = networks.get(b), networks.get(b, True)
        tasks.append((f"{b}_A", *a))
        if a != with_exit:
            tasks.append((f"{b}_B", *with_exit))
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else os.cpu_count()) as pool:
        list(pool.map(job, tasks))
