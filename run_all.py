"""Runs every step in order. Usage: python run_all.py [FIRST_STEP]   (for example, `python run_all.py 8` starts at step 8)"""
import subprocess
import sys
import time
from pathlib import Path

STEPS = ["01_fetch_gallery.py", "02_measures.py", "03_null_replicates.py", "04_null_models.py", "05_collections.py", "06_year_author.py",
         "07_checks_and_endings.py", "08_groups.py", "08_groups.py --choice-only", "09_recognition.py", "10_models.py",
         "10_models.py --choice-only", "11_shapley.py", "11_shapley.py --choice-only", "12_figures.py", "13_check_article.py"]

first = int(sys.argv[1]) if len(sys.argv) > 1 else 1
folder = Path(__file__).resolve().parent / "analysis"
for step in STEPS:
    if int(step[:2]) < first:
        continue
    print(f"== {step}", flush=True)
    start = time.time()
    script, *options = step.split()
    done = subprocess.run([sys.executable, str(folder / script), *options])
    if done.returncode:
        sys.exit(done.returncode)
    print(f"   {time.time() - start:.0f} s", flush=True)
