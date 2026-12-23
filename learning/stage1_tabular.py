"""Stage 1 of Algorithm 1: tabular parent sets, scored jointly with the latent state (Section 2.3).

Starting from the conference structure, the search refines the table parents of each state variable and of the next
latent state for a given number of latent levels K, re-scoring on the posteriors of each E-step until the structure
stops changing. The number of levels is chosen by the Bayesian Information Criterion over K in {5, 8, 12}; K = 8 won.

    python -m learning.stage1_tabular fit    <tag> <K> <seed>       resumable EM from the current start
    python -m learning.stage1_tabular search <tag> <K> <seed> <new> one structure step from a converged fit
    python -m learning.stage1_tabular eval   <tag> <K> <seed>       score it on the external cohort

Each fit call runs for CTADBN_BUDGET seconds (default 150) and can be repeated until it reports that it is done.
Structures are written to specs/, fitted parameters to cache/, scores to results/.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os
import pickle
import time

import numpy as np
import pandas as pd

from ctadbn import data, dbn, evaluation as ev
from ctadbn.paths import RESULTS
from ctadbn.search import (CAND_H, CAND_X, MAXP_H, MAXP_X, SC, SCORE, fold_ids, hill, load_spec, mfile,
                           onehot, save_spec, score_h, score_h_cv, score_x, score_x_cv)

stage = sys.argv[1]
if stage == "fit":
    tag, K, seed = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); spec = load_spec(tag)[0]; D = data.load("mimic_iv"); f = mfile(tag, K, seed)
    S = pickle.load(open(f, "rb")) if f.exists() else dict(P=None, LL=[], done=False)
    if not S["done"]:
        P, LL, done = dbn.em(spec, D, K, P=S["P"], seed=1000 + seed, LL=S["LL"], budget=float(os.environ.get("CTADBN_BUDGET", 150)),
                             save_cb=lambda P_, LL_, d_: pickle.dump(dict(P=P_, LL=list(LL_), done=d_), open(f, "wb")))
        S = dict(P=P, LL=LL, done=done); pickle.dump(S, open(f, "wb"))
    print(tag, K, seed, "iterations", len(S["LL"]), "LL", round(S["LL"][-1], 1), "done" if S["done"] else "not finished", flush=True)

if stage == "search":
    tag, K, seed, new = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]; t0 = time.time()
    spec, pn, ln, tr = load_spec(tag); S = pickle.load(open(mfile(tag, K, seed), "rb")); assert S["done"]
    D = data.load("mimic_iv"); V = D["V"]; nr = data.next_rows(D); counts, o = dbn.estep(spec, S["P"], D, K, keep_post=True); g, xi = o["gamma"], o["xi"]; fold = fold_ids(D, nr)
    pn2, ln2, rep = {}, {}, []
    for c in SC:
        fx = (lambda s, t: score_x_cv(V, nr, c, s, t, g, K, fold)) if SCORE == "cv" else (lambda s, t: score_x(V, nr, c, s, t, g, K))
        Sx, lat, b, log = hill(fx, (pn[c], ln[c]), CAND_X, MAXP_X, toggles=(True, False))
        pn2[c], ln2[c] = Sx, lat; rep.append({"family": data.NAMES9[SC.index(c)], "before": str(pn[c]) + (" +H" if ln[c] else ""), "after": str(Sx) + (" +H" if lat else ""), "moves": " ".join(log)})
    fh = (lambda s, t: score_h_cv(V, nr, s, xi, K, fold)) if SCORE == "cv" else (lambda s, t: score_h(V, nr, s, xi, K))
    Sh, _, b, log = hill(fh, (tr, None), CAND_H, MAXP_H)
    rep.append({"family": "H'", "before": str(tr), "after": str(Sh), "moves": " ".join(log)})
    save_spec(new, pn2, ln2, Sh); spec2 = dbn.spec_from(pn2, ln2, Sh)
    # warm start: M-step of the expected counts under the new structure (same posteriors)
    P2 = dbn.init(spec2, K, 0); cnt = {k: np.zeros_like(v) for k, v in P2.items()}; fr = D["start"]
    for f in spec2:
        if f["child"] == "H":
            if f["rows"] == "first": cnt[f["share"]] = counts["H_first"]
            else:
                vals = [(V[nr, p] if lag == 0 else V[nr - 1, p]) for p, lag in f["obs"]]; cfg = np.ravel_multi_index(vals, [dbn.SIZE[p] for p, _ in f["obs"]]) if f["obs"] else np.zeros(len(nr), int)
                cnt[f["share"]] = (onehot(cfg, cnt[f["share"]].size // (K * K)) @ xi[nr].reshape(len(nr), K * K)).reshape(cnt[f["share"]].shape)
        elif f["tag"] != "state" or f["rows"] == "first": cnt[f["share"]] = counts[f["share"]] if f["share"] in counts else cnt[f["share"]]
        else:
            rows = nr; cfg, nc = dbn.cfg_index(f, V, rows); key = cfg * 5 + V[rows, f["child"]]
            if f["latent"]: cnt[f["share"]] = (onehot(key, nc * 5) @ g[rows]).reshape(nc, 5, K).transpose(0, 2, 1).reshape(cnt[f["share"]].shape)
            else: cnt[f["share"]] = np.bincount(key, minlength=nc * 5).reshape(cnt[f["share"]].shape).astype(float)
    pickle.dump(dict(P=dbn.mstep(P2, cnt), LL=[], done=False), open(mfile(new, K, seed), "wb"))
    R = pd.DataFrame(rep); R.to_csv(RESULTS / f"parentsearch_{tag}_to_{new}_K{K}{data.SUFFIX}.csv", index=False); pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80)
    print(R.to_string(index=False), f"\nchanged: {not (pn2 == pn and ln2 == ln and sorted(Sh) == sorted(tr))}  ({time.time() - t0:.0f}s)")

if stage == "eval":
    tag, K, seed = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); spec = load_spec(tag)[0]; S = pickle.load(open(mfile(tag, K, seed), "rb")); assert S["done"]
    Di = data.load("mimic_iv"); _, o = dbn.estep(spec, S["P"], Di, K); k = dbn.n_params(spec, S["P"], K); n = len(Di["V"])
    extra = {"family": "tabular DBN", "K": K, "seed": seed, "spec": tag, "train_LL_state": o["LL_state"], "n_params": k, "BIC_state": -2 * o["LL_state"] + k * np.log(n)}
    D = data.load("carevue"); pred, joint, wi = ev.dbn_predictors(spec, S["P"], K, D)
    r = ev.evaluate(f"dbn_{tag}_K{K}_s{seed}", pred, joint, wi, D, extra)
    print({k_: (round(v, 4) if isinstance(v, float) else v) for k_, v in r.items() if not k_.endswith((" lo", " hi")) and not k_.startswith(("LL_", "JS_")) or k_ in ("LL_joint", "LL_sum9", "JS_mean", "LL_MAP")})
