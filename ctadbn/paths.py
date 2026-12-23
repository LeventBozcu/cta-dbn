"""Where the repository keeps its files.

    data/     cohort files built by the extraction step (patient level, never committed)
    cache/    modelling files, fitted parameters and posteriors (patient level, never committed)
    results/  aggregate tables behind the paper's tables and figures (committed)
    model/    the fitted model and its card
    specs/    the learned structures

Set CTADBN_DATA, CTADBN_CACHE or CTADBN_RESULTS to put any of them elsewhere.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("CTADBN_DATA_DIR", ROOT / "data"))
CACHE = Path(os.environ.get("CTADBN_CACHE", ROOT / "cache"))
RESULTS = Path(os.environ.get("CTADBN_RESULTS", ROOT / "results"))
MODEL = ROOT / "model"
SPECS = ROOT / "specs"
FIGURES = ROOT / "figures"

for _p in (CACHE, RESULTS):
    _p.mkdir(parents=True, exist_ok=True)
