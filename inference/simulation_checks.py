"""Simulated against observed event rates and recovery (Fig. 2b, Table S6).

Compares the share of windows the simulation puts in each condition with the share observed, on the same rows, and
reports the recovery gap at 12 and 24 hours that the Discussion refers to.

  python -m inference.simulation_checks <structure tag> [seed]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pickle

import numpy as np
import pandas as pd

from ctadbn import additive as ad, data, dbn
from ctadbn.paths import RESULTS

tag = sys.argv[1]; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
from sklearn.metrics import roc_auc_score
spec, _, add, _ = ad.load_spec(tag); P = pickle.load(open(ad.mfile(tag, seed), "rb"))["P"]; K = ad.K; SC = dbn.STATE_COLS
nxt = {f["child"]: f for f in spec if f["rows"] == "next"}
D = data.load("carevue"); V = D["V"]; alpha, _, _ = dbn.forward(spec, P, D, K)
n = len(V); first = np.zeros(n, bool); first[D["start"]] = True
seg = np.cumsum(first) - 1; start = np.where(first)[0]; L = np.diff(np.r_[start, n]); segL = L[seg]; pos = np.arange(n) - start[seg]
HOR, S = 6, 200
def cat(p, u): return np.minimum((u[:, None] > np.cumsum(p, 1)).sum(1), p.shape[1] - 1)
def run(r, seed_):
    rng = np.random.default_rng(seed_); m = len(r); X = np.repeat(V[r], S, 0); H = cat(np.repeat(alpha[r], S, 0), rng.random(m * S))
    obs = -np.ones((m, HOR, 2), int)
    for k in range(1, HOR + 1):
        ok = pos[r] + k < segL[r]; obs[ok, k - 1] = V[r[ok] + k][:, [8, 9]]
    out = np.zeros((m, HOR, 9, 5), np.float32); base = np.repeat(np.arange(m), S)
    for k in range(HOR):
        U = rng.random((m * S, 12)); fH = nxt["H"]
        Hn = cat(P[fH["share"]][tuple(X[:, c] for c, _ in fH["obs"]) + (H,)], U[:, 0])
        Xn = X.copy()
        for j, c in enumerate(SC):
            f = nxt[c]; Xn[:, c] = cat(P[f["share"]][tuple(X[:, col] for col, _ in f["obs"]) + (Hn,)], U[:, 1 + j])
        for j, c in enumerate(SC): Xn[:, 13 + j] = X[:, c]
        Xn[:, 22], Xn[:, 23] = X[:, 8], X[:, 9]
        fi, fv = nxt[8], nxt[9]
        iv = cat(P[fi["share"]][tuple(Xn[:, col] for col, _ in fi["obs"])], U[:, 10]); vp = cat(P[fv["share"]][tuple(Xn[:, col] for col, _ in fv["obs"])], U[:, 11])
        ot = np.repeat(obs[:, k], S, 0); use = ot[:, 0] >= 0; Xn[:, 8] = np.where(use, ot[:, 0], iv); Xn[:, 9] = np.where(use, ot[:, 1], vp)
        for j, c in enumerate(SC): out[:, k, j] = np.bincount(base * 5 + Xn[:, c], minlength=m * 5).reshape(m, 5) / S
        X, H = Xn, Hn
    return out
rows = []
pool = np.where((segL >= 12) & (pos + 1 < segL) & (V[:, 1] <= 1))[0]
R = run(pool, 11)
for k in range(1, HOR + 1):
    ok = pos[pool] + k < segL[pool]; y = (V[pool[ok] + k, 1] >= 2).astype(int); p = R[ok, k - 1, 1, 2:].sum(1)
    rows.append(dict(tag=tag, cohort="hypotensive pool", hours=4 * k, n=int(ok.sum()), pred=p.mean(), obs=y.mean(), auroc=roc_auc_score(y, p)))
st = start; R = run(st, 7)
for k in range(1, HOR + 1):
    ok = L > k
    for name, j, fn in [("MAP < 65", 1, lambda b: b <= 1), ("SOFA >= 10", 8, lambda b: b == 4), ("Lactate >= 4", 0, lambda b: b >= 3)]:
        c = SC[j]; y = fn(V[st[ok] + k, c]).astype(int); p = R[ok, k - 1, j][:, [b for b in range(5) if fn(b)]].sum(1)
        rows.append(dict(tag=tag, cohort="first window: " + name, hours=4 * k, n=int(ok.sum()), pred=p.mean(), obs=y.mean(), auroc=roc_auc_score(y, p)))
res = pd.DataFrame(rows); res.to_csv(RESULTS / f"sim_check_{tag}_s{seed}.csv", index=False)
print(res[res.hours.isin([4, 12, 24])].round(3).to_string())
