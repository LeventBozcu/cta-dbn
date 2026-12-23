"""Additive links between state variables, fitted by L-BFGS inside the M-step (Section 2.2, Eq. 2; Section 2.3).

With the latent state a parent of every variable, each extra tabular parent multiplies the table by its number of
levels, so BIC rejects almost every link between variables. Here each state family keeps a tabular core over its own
previous level (and the fluid level for MAP and CFB) crossed with the latent state, and every other parent z enters
as an additive term

    log P(x_t+1 | core, z_1..z_m, h) = theta[core, h, x_t+1] + sum_j phi_j[z_j, x_t+1] - log Z,

which costs 16 free parameters per five-level parent instead of 640. The full table is materialised afterwards, so
inference, prediction and the packaged model are unchanged. search() is the link search of Stage 2 and Stage 3.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

from . import dbn, search as sm
from .data import NAMES9, next_rows
from .paths import CACHE, SPECS

SC = dbn.STATE_COLS
K = 8
MAXADD = int(os.environ.get("CTADBN_MAXADD", 4))
NM = dict(zip(SC, NAMES9)); NM.update({8: "IV", 9: "VP"})
NM.update({13 + j: n + "(t-1)" for j, n in enumerate(NAMES9)})
CORE = {c: [(c, 1)] + ([(8, 1)] if c in (1, 7) else []) for c in SC}   # own previous level (+ fluid for MAP and CFB)
mfile = lambda tag, seed=0: CACHE / f"linkfit_{tag}_K{K}_s{seed}.pkl"
sfile = lambda tag: SPECS / f"linkspec_{tag}.json"



def save_spec(tag, add, tr):
    pn = {c: sorted(CORE[c] + [(z, 1) for z in add[c]]) for c in SC}
    json.dump({"parents_next": {str(c): v for c, v in pn.items()}, "latent_next": {str(c): True for c in SC}, "trans_obs": tr,
               "additive": {str(c): add[c] for c in SC}}, open(sfile(tag), "w"))
def load_spec(tag):
    J = json.load(open(sfile(tag))); pn = {int(k): [tuple(x) for x in v] for k, v in J["parents_next"].items()}
    add = {int(k): v for k, v in J["additive"].items()}; tr = [tuple(x) for x in J["trans_obs"]]
    return dbn.spec_from(pn, {c: True for c in SC}, tr), pn, add, tr

def loglin(N, add_axes, w0=None, ess=1.0, l2=1e-3, gtol=1e-6, maxiter=2000):
    """Fit one family. N: expected counts (parent sizes, K, 5). add_axes: the axes that enter additively.
    Returns the full table, the packed weights (theta then each phi) and the expected log-likelihood on N."""
    X = N + ess / N.size; nd = N.ndim; add_axes = tuple(add_axes)
    if not add_axes: P = X / X.sum(-1, keepdims=True); return P, None, float(np.sum(N * np.log(P)))
    ths = tuple(1 if a in add_axes else s for a, s in enumerate(N.shape)); phs = [tuple(s if b in (a, nd - 1) else 1 for b, s in enumerate(N.shape)) for a in add_axes]
    sz = [int(np.prod(ths))] + [int(np.prod(s)) for s in phs]; cut = np.cumsum(sz)[:-1]; Xs = X.sum(-1, keepdims=True)
    def unpack(w): p = np.split(w, cut); return p[0].reshape(ths), [q.reshape(s) for q, s in zip(p[1:], phs)]
    def f(w):
        th, ph = unpack(w); Lg = th + sum(ph); Lg = Lg - logsumexp(Lg, -1, keepdims=True); R = X - Xs * np.exp(Lg)
        ll = float(np.sum(X * Lg)) - 0.5 * l2 * sum(float(np.sum(q * q)) for q in ph)
        g = [R.sum(axis=add_axes, keepdims=True).ravel()] + [(R.sum(axis=tuple(b for b in range(nd) if b not in (a, nd - 1)), keepdims=True) - l2 * q).ravel() for a, q in zip(add_axes, ph)]
        return -ll, -np.concatenate(g)
    if w0 is None or len(w0) != sum(sz): th0 = np.log(X.sum(axis=add_axes, keepdims=True)); th0 -= th0.mean(-1, keepdims=True); w0 = np.r_[th0.ravel(), np.zeros(sum(sz[1:]))]
    r = minimize(f, w0, jac=True, method="L-BFGS-B", options=dict(maxiter=maxiter, ftol=1e-12 if gtol < 1e-5 else 1e-9, gtol=gtol))
    th, ph = unpack(r.x); Lg = th + sum(ph); Lg = Lg - logsumexp(Lg, -1, keepdims=True); return np.exp(Lg), r.x, float(np.sum(N * Lg))

def add_axes_of(c, add, obs): return [i for i, (p, _) in enumerate(obs) if p in add[c]]
def k_family(c, add):
    nc = int(np.prod([dbn.SIZE[p] for p, _ in CORE[c]])); return nc * K * 4 + sum(4 * (dbn.SIZE[z] - 1) for z in add[c])   # 16 per 5-level parent
def n_params(spec, P, add):
    n = dbn.n_params(spec, P, K)
    for c in SC:   # replace the tabular count of each next-row state family by the factorised count
        f = [f for f in spec if f["name"] == f"x{c}_next"][0]; s = P[f["share"]].shape; n += k_family(c, add) - int(np.prod(s[:-1])) * (s[-1] - 1)
    return n

def fam_counts(V, nr, c, obs, g):
    cfg = np.ravel_multi_index([V[nr - 1, p] for p, _ in obs], [dbn.SIZE[p] for p, _ in obs]); nc = int(np.prod([dbn.SIZE[p] for p, _ in obs]))
    key = cfg * 5 + V[nr, c]; N = (sm.onehot(key, nc * 5) @ g[nr]).reshape(nc, 5, K).transpose(0, 2, 1)
    return N.reshape(tuple(dbn.SIZE[p] for p, _ in obs) + (K, 5))

def search(D, g, add0, log, prog=None):
    V = D["V"]; nr = next_rows(D); n = len(nr); add = {}; rep = []
    done = json.load(open(prog)) if prog and os.path.exists(prog) else {}
    for c in SC:
        if str(c) in done: add[c] = done[str(c)]["add"]; rep.append(done[str(c)]["rep"]); continue
        def score(A):
            obs = sorted(CORE[c] + [(z, 1) for z in A]); N = fam_counts(V, nr, c, obs, g); _, _, ll = loglin(N, [i for i, (p, _) in enumerate(obs) if p in A], gtol=1e-3)
            k = int(np.prod([dbn.SIZE[p] for p, _ in CORE[c]])) * K * 4 + 16 * len(A); return ll - 0.5 * k * np.log(n), ll
        A = list(add0[c]); best, ll0 = score(A); moves = []; cache = {}
        while True:
            cand = [A + [z] for z in SC if z != c and z not in A and len(A) < MAXADD] + [[x for x in A if x != z] for z in A]
            vals = []
            for B in cand:
                key = tuple(sorted(B)); cache.setdefault(key, score(sorted(B))); vals.append((cache[key][0], sorted(B)))
            if not vals: break
            v, B = max(vals, key=lambda t: t[0])
            if v <= best + 1e-6: break
            moves.append(("+" + NM[(set(B) - set(A)).pop()]) if len(B) > len(A) else ("-" + NM[(set(A) - set(B)).pop()]) ); A, best = B, v
        add[c] = sorted(A); rep.append(dict(family=NM[c], before=",".join(NM[z] for z in add0[c]), after=",".join(NM[z] for z in add[c]), moves=" ".join(moves), BIC=best))
        if log: print(rep[-1], flush=True)
        if prog: done[str(c)] = dict(add=add[c], rep={k: (float(v) if k == "BIC" else v) for k, v in rep[-1].items()}); json.dump(done, open(prog, "w"))
    return add, pd.DataFrame(rep)

def mstep(spec, P, counts, add, W):
    P = dbn.mstep(P, counts); W = dict(W or {})
    for c in SC:
        f = [f for f in spec if f["name"] == f"x{c}_next"][0]; ax = add_axes_of(c, add, f["obs"])
        if ax: P[f["share"]], W[c], _ = loglin(counts[f["share"]], ax, W.get(c), maxiter=40)   # generalised EM: warm-started partial M-step
    return P, W

def warm(spec, P_old, D, g, xi, add):
    """Warm start a new structure from the posteriors of the old one; unchanged families keep their tables."""
    V = D["V"]; nr = next_rows(D); P = {}; W = {}
    for f in spec:
        if f["share"] in P: continue
        if f["tag"] == "state" and f["rows"] == "next":
            c = f["child"]; N = fam_counts(V, nr, c, f["obs"], g); ax = add_axes_of(c, add, f["obs"])
            P[f["share"]], w, _ = loglin(N, ax, maxiter=300); W[c] = w
        else: P[f["share"]] = P_old[f["share"]]
    return P, W
