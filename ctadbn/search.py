"""Greedy structure search over tabular parent sets, scored on expected counts (Section 2.3, Stage 1).

Each family is scored by the Bayesian Information Criterion on the expected counts of the current E-step (Eq. 4), or,
with CTADBN_SCORE=cv, by a five-fold held-out expected log-likelihood over stays. hill() applies the best add, delete
or swap until the score stops improving. Structures are stored as JSON in specs/.
"""
import json
import os

import numpy as np
import scipy.sparse as sp

from . import dbn
from .paths import CACHE, SPECS

SC = dbn.STATE_COLS
SCORE = os.environ.get("CTADBN_SCORE", "bic")
NF = 5


CAND_X = [(p, 1) for p in SC + [8, 9]] + ([(13 + j, 1) for j in range(11)] if os.environ.get('LAG2') else []); CAND_H = [(8, 1), (9, 1), (12, 0)] + [(p, 1) for p in SC] + ([(22, 1), (23, 1)] if os.environ.get('LAG2') else [])
MAXP_X, MAXP_H = 4, 3
mfile = lambda tag, K, seed: CACHE / f"fit_{tag}_K{K}_s{seed}.pkl"
sfile = lambda tag: SPECS / f"spec_{tag}.json"

def save_spec(tag, pn, ln, tr):
    json.dump({"parents_next": {str(k): v for k, v in pn.items()}, "latent_next": {str(k): v for k, v in ln.items()}, "trans_obs": tr}, open(sfile(tag), "w"))
def load_spec(tag):
    J = json.load(open(sfile(tag))); pn = {int(k): [tuple(x) for x in v] for k, v in J["parents_next"].items()}
    ln = {int(k): v for k, v in J["latent_next"].items()}; tr = [tuple(x) for x in J["trans_obs"]]
    return dbn.spec_from(pn, ln, tr, trt_latent=J.get("trt_latent", False)), pn, ln, tr

def onehot(key, ncol):
    return sp.csr_matrix((np.ones(len(key)), (key, np.arange(len(key)))), shape=(ncol, len(key)))

def score_x(V, nr, c, S, latent, gamma, K):
    cfg = np.ravel_multi_index([V[nr - 1, p] for p, _ in S], [dbn.SIZE[p] for p, _ in S]) if S else np.zeros(len(nr), int)
    nc = int(np.prod([dbn.SIZE[p] for p, _ in S])) if S else 1; key = cfg * 5 + V[nr, c]
    if latent: N = (onehot(key, nc * 5) @ gamma[nr]).reshape(nc, 5, K).transpose(0, 2, 1); k = nc * K * 4
    else: N = np.bincount(key, minlength=nc * 5).reshape(nc, 5).astype(float); k = nc * 4
    tot = N.sum(-1, keepdims=True); ll = float(np.sum(N * np.log(np.where(N > 0, N, 1) / np.where(tot > 0, tot, 1))))
    return ll - 0.5 * k * np.log(len(nr)), ll, k

def score_h(V, nr, S, xi, K):
    vals = [(V[nr, p] if lag == 0 else V[nr - 1, p]) for p, lag in S]
    cfg = np.ravel_multi_index(vals, [dbn.SIZE[p] for p, _ in S]) if S else np.zeros(len(nr), int); nc = int(np.prod([dbn.SIZE[p] for p, _ in S])) if S else 1
    N = (onehot(cfg, nc) @ xi[nr].reshape(len(nr), K * K)).reshape(nc, K, K); k = nc * K * (K - 1)
    tot = N.sum(-1, keepdims=True); ll = float(np.sum(N * np.log(np.where(N > 0, N, 1) / np.where(tot > 0, tot, 1))))
    return ll - 0.5 * k * np.log(len(nr)), ll, k

# Each family is scored by the 5-fold, stay-level held-out expected log-likelihood of its CPT, with the CPT estimated exactly
# as the M-step does (Dirichlet pseudo-count ess / CPT size per cell) from the other four folds' expected counts.
# Unlike training log-likelihood (which never decreases when a parent is added) this rewards an arc only if it improves the
# prediction of unseen stays; unlike BIC it does not charge log(n)/2 per free parameter.
def fold_ids(D, rows):
    st = D["icustayid"][D["seg"][rows]]; u, inv = np.unique(st, return_inverse=True)
    f = np.empty(len(u), int); f[np.random.default_rng(2026).permutation(len(u))] = np.arange(len(u)) % NF; return f[inv]

def _cv(Nf, ess=1.0):
    tot = Nf.sum(0); a = ess / tot.size; tr = tot[None] - Nf
    th = (tr + a) / (tr.sum(-1, keepdims=True) + a * tot.shape[-1]); return float(np.sum(Nf * np.log(th)))

def score_x_cv(V, nr, c, S, latent, gamma, K, fold):
    cfg = np.ravel_multi_index([V[nr - 1, p] for p, _ in S], [dbn.SIZE[p] for p, _ in S]) if S else np.zeros(len(nr), int)
    nc = int(np.prod([dbn.SIZE[p] for p, _ in S])) if S else 1; key = fold * (nc * 5) + cfg * 5 + V[nr, c]
    if latent: Nf = (onehot(key, NF * nc * 5) @ gamma[nr]).reshape(NF, nc, 5, K).transpose(0, 1, 3, 2); k = nc * K * 4
    else: Nf = np.bincount(key, minlength=NF * nc * 5).reshape(NF, nc, 5).astype(float); k = nc * 4
    ll = _cv(Nf); return ll, ll, k

def score_h_cv(V, nr, S, xi, K, fold):
    vals = [(V[nr, p] if lag == 0 else V[nr - 1, p]) for p, lag in S]
    cfg = np.ravel_multi_index(vals, [dbn.SIZE[p] for p, _ in S]) if S else np.zeros(len(nr), int); nc = int(np.prod([dbn.SIZE[p] for p, _ in S])) if S else 1
    Nf = (onehot(fold * nc + cfg, NF * nc) @ xi[nr].reshape(len(nr), K * K)).reshape(NF, nc, K, K); ll = _cv(Nf); return ll, ll, nc * K * (K - 1)

def hill(score, cur, cands, maxp, toggles=(None,)):
    """Greedy add, delete or swap (and an optional latent-parent toggle) while the score improves."""
    cache = {}
    def sc(S, t): key = (tuple(sorted(S)), t); cache.setdefault(key, score(sorted(S), t)); return cache[key][0]
    S, t = list(cur[0]), cur[1]; best = sc(S, t); log = []
    while True:
        moves = []
        for a in cands:
            if a not in S and len(S) < maxp: moves.append((S + [a], t, f"+{a}"))
        for a in S:
            moves.append(([b for b in S if b != a], t, f"-{a}"))
            for b in cands:
                if b not in S: moves.append(([x for x in S if x != a] + [b], t, f"{a}->{b}"))
        for tt in toggles:
            if tt is not None and tt != t: moves.append((S, tt, f"latent={tt}"))
        vals = [(sc(m[0], m[1]), m) for m in moves]
        if not vals: break
        v, m = max(vals, key=lambda z: z[0])
        if v <= best + 1e-6: break
        best, S, t = v, m[0], m[1]; log.append(m[2])
    return sorted(S), t, best, log
