"""Stage 2 of Algorithm 1: links between state variables as additive terms (Section 2.3).

The tables of Stage 1 are reduced to the core of Eq. (2) and every link between state variables is searched as an
additive term, at 16 parameters each, so the search over organ-system links is both cheaper and less constrained.

    python -m learning.stage2_links init   <new>              start from the Stage 1 structure and search
    python -m learning.stage2_links fit    <tag> [seed]       resumable EM from the current start
    python -m learning.stage2_links search <tag> <new> [seed] one further link search from a converged fit
    python -m learning.stage2_links eval   <tag> [seed]       score it on the external cohort

CTADBN_MAXADD caps the links per variable (4 in the paper; 3 gives the comparison row of Table S2).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os
import pickle
import time

import numpy as np

from ctadbn import data, dbn, evaluation as ev, search
from ctadbn.paths import CACHE, RESULTS
from ctadbn.additive import K, NM, SC, load_spec, mfile, mstep, n_params, save_spec, warm
from ctadbn.additive import search as link_search

stage = sys.argv[1]
stage = sys.argv[1]
if stage in ("init", "search"):
    t0 = time.time()
    if stage == "init":
        spec0, pn0, _, tr = search.load_spec("stage1"); S0 = pickle.load(open(search.mfile("stage1", K, 0), "rb")); P0 = S0["P"]; new, seed = sys.argv[2], 0
        add0 = {c: [] for c in SC}; src = "stage1"
    else:
        tag, new = sys.argv[2], sys.argv[3]; seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
        spec0, _, add0, tr = load_spec(tag); S0 = pickle.load(open(mfile(tag, seed), "rb")); assert S0["done"]; P0 = S0["P"]; src = tag
    D = data.load("mimic_iv"); _, o = dbn.estep(spec0, P0, D, K, keep_post=True); g, xi = o["gamma"], o["xi"]
    add, R = link_search(D, g, add0, True, prog=str(CACHE / f"linksearch_progress_{src}_to_{new}{data.SUFFIX}.json")); save_spec(new, add, tr); spec = load_spec(new)[0]
    if stage == "init" or add != add0:
        P, W = warm(spec, P0, D, g, xi, add); pickle.dump(dict(P=P, W=W, LL=[], done=False), open(mfile(new, seed), "wb"))
    R.to_csv(RESULTS / f"linksearch_{src}_to_{new}{data.SUFFIX}.csv", index=False); print(f"changed: {add != add0}  ({time.time() - t0:.0f}s)")

if stage == "fit":
    tag = sys.argv[2]; seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0; spec, _, add, _ = load_spec(tag); f = mfile(tag, seed)
    S = pickle.load(open(f, "rb")) if f.exists() else dict(P=dbn.init(spec, K, 1000 + seed), W={}, LL=[], done=False)
    D = data.load("mimic_iv"); t0 = time.time(); P, W, LL = S["P"], S["W"], list(S["LL"]); done = S["done"]; budget = float(os.environ.get("CTADBN_BUDGET", 150))
    while not done and time.time() - t0 < budget:
        counts, o = dbn.estep(spec, P, D, K); P, W = mstep(spec, P, counts, add, W); v = o["LL"]
        done = (len(LL) > 0 and abs(v - LL[-1]) / ((abs(v) + abs(LL[-1])) / 2) < 1e-5) or len(LL) >= 300; LL.append(v)
        pickle.dump(dict(P=P, W=W, LL=LL, done=done), open(f, "wb"))
    print(tag, seed, "iterations", len(LL), "LL", round(LL[-1], 1), "done" if done else "not finished", f"({time.time() - t0:.0f}s)", flush=True)

if stage == "eval":
    tag = sys.argv[2]; seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0; spec, _, add, _ = load_spec(tag); S = pickle.load(open(mfile(tag, seed), "rb")); assert S["done"]
    Di = data.load("mimic_iv"); _, o = dbn.estep(spec, S["P"], Di, K); k = n_params(spec, S["P"], add); n = len(Di["V"])
    extra = {"family": "factorised DBN", "K": K, "seed": seed, "spec": tag, "train_LL_state": o["LL_state"], "n_params": k, "BIC_state": -2 * o["LL_state"] + k * np.log(n),
             "arcs": "; ".join(f"{NM[z]}->{NM[c]}" for c in SC for z in add[c])}
    D = data.load("carevue"); pred, joint, wi = ev.dbn_predictors(spec, S["P"], K, D)
    r = ev.evaluate(f"dbn_{tag}_K{K}_s{seed}", pred, joint, wi, D, extra)
    print({k_: (round(v, 4) if isinstance(v, float) else v) for k_, v in r.items() if k_ in ("n_params", "BIC_state", "LL_sum9", "LL_joint", "JS_mean", "pool_AUROC", "pool_brier", "arcs")})
