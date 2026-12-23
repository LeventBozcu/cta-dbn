"""Stage 3 of Algorithm 1: each variable's own level one window earlier (Section 2.3).

For every state variable the search scores adding its own level one window earlier as an additive term (20
parameters, with a sixth row for a stay's first window). This memory term lets the model tell a stable level from
one that has just changed. It is own history, not a link between variables, so it does not count against the limit
of four links per variable. The Bayesian Information Criterion kept it for all nine variables.

    python -m learning.stage3_memory <from> <new> [seed]      repeat until it prints "saved"
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import os
import pickle
import time

import numpy as np

from ctadbn import additive as ad, data, dbn
from ctadbn.paths import CACHE

src, new = sys.argv[1], sys.argv[2]; seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
t0 = time.time(); K, SC = ad.K, dbn.STATE_COLS
spec0, _, add0, tr = ad.load_spec(src); P0 = pickle.load(open(ad.mfile(src, seed), "rb"))["P"]
gf = CACHE / f"posterior_{src}_s{seed}{data.SUFFIX}.npy"; prog = CACHE / f"memorysearch_{src}_to_{new}_s{seed}{data.SUFFIX}.json"
D = data.load("mimic_iv")
if not gf.exists():
    _, o = dbn.estep(spec0, P0, D, K, keep_post=True); np.save(gf, o["gamma"].astype(np.float32)); print("posteriors saved", round(time.time() - t0), "s", flush=True)
g = np.load(gf).astype(float); V = D["V"]; nr = data.next_rows(D); n = len(nr)
done = json.load(open(prog)) if prog.exists() else {}
def score(c, A):
    obs = sorted(ad.CORE[c] + [(z, 1) for z in A]); N = ad.fam_counts(V, nr, c, obs, g)
    _, _, ll = ad.loglin(N, [i for i, (p, _) in enumerate(obs) if p in A], gtol=1e-3, maxiter=400)
    k = int(np.prod([dbn.SIZE[p] for p, _ in ad.CORE[c]])) * K * 4 + sum(4 * (dbn.SIZE[z] - 1) for z in A)
    return ll - 0.5 * k * np.log(n), ll
part = json.load(open(str(prog) + ".part")) if os.path.exists(str(prog) + ".part") else {}
for j, c in enumerate(SC):
    if str(c) in done: continue
    for which, A in (("base", list(add0[c])), ("own2", sorted(list(add0[c]) + [13 + j]))):
        key = f"{c}_{which}"
        if key in part: continue
        if time.time() - t0 > 60: break
        part[key] = score(c, A); json.dump(part, open(str(prog) + ".part", "w")); print(ad.NM[c], which, round(time.time() - t0), "s", flush=True)
    if f"{c}_base" in part and f"{c}_own2" in part:
        (b0, l0), (b1, l1) = part[f"{c}_base"], part[f"{c}_own2"]
        done[str(c)] = dict(name=ad.NM[c], bic_gain=float(b1 - b0), ll_gain=float(l1 - l0), add=bool(b1 > b0))
        json.dump(done, open(prog, "w")); print(done[str(c)], flush=True)
    else:
        break
if len(done) == len(SC):
    add = {c: sorted(list(add0[c]) + ([13 + j] if done[str(c)]["add"] else [])) for j, c in enumerate(SC)}
    ad.save_spec(new, add, tr); spec, _, add, _ = ad.load_spec(new)
    if not ad.mfile(new, seed).exists():
        P, W = ad.warm(spec, P0, D, g, None, add); pickle.dump(dict(P=P, W=W, LL=[], done=False), open(ad.mfile(new, seed), "wb"))
    print("saved", new, {ad.NM[c]: [ad.NM[z] for z in add[c]] for c in SC}, round(time.time() - t0), "s")
