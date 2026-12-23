"""Scoring a fitted model on the external cohort (Section 2.5).

evaluate() writes one row per model to results/eval_<name>.csv: the log-loss of each state variable and of all nine
jointly (Table 3), the Jensen-Shannon divergence against the empirical next-level distributions, and the
treatment-response contrasts in the hypotensive pool (Fig. 3a-b). The mortality metrics and their paired bootstrap
(Table 4) are the functions at the end of this module.
"""
import pickle

import numpy as np
import pandas as pd

from . import dbn
from .data import EPS, GROUPS, NAMES9, SC, boot, load, next_rows, pool_rows, split, stay_of_row
from .data import SUFFIX, VERSION
from .paths import CACHE, RESULTS

SEED = 1
B = 1000
N_BINS_ECE = 10


def js_divergence(pred, D, rows):
    """Jensen-Shannon divergence per variable between model and empirical next-level distributions (Table 3),
    in every configuration of the conference parent sets with at least 50 test transitions."""
    V = D["V"]; pa = dbn.embc_parents(); out = {}
    for j, c in enumerate(SC):
        key = np.ravel_multi_index([V[rows - 1, p] for p, _ in pa[c]], [5] * len(pa[c])); x = V[rows, c]; nc = 5 ** len(pa[c])
        sup = np.bincount(key, minlength=nc); emp = np.zeros((nc, 5)); np.add.at(emp, (key, x), 1); mod = np.zeros((nc, 5)); np.add.at(mod, key, pred[rows, j])
        J, w = [], []
        for k in np.where(sup >= 50)[0]:
            p = emp[k] / sup[k] + EPS; p /= p.sum(); q = mod[k] / sup[k] + EPS; q /= q.sum(); m = (p + q) / 2
            J.append(0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m))); w.append(sup[k])
        out[NAMES9[j]] = float(np.average(J, weights=w))
    return out

def evaluate(name, pred, joint, whatif, D=None, extra=None, save=True):
    """pred (n_rows, 9, 5) one-step predictive at non-first rows; joint (n_rows,) log p(9 states | past);
    whatif(rows, iv, vp) -> (len(rows), 5) predicted MAP bin distribution at row + 1."""
    D = D or load("carevue"); V = D["V"]; r = next_rows(D); res = {"model": name}; res.update(extra or {})
    ll = [-np.log(pred[r, j, V[r, c]] + EPS).mean() for j, c in enumerate(SC)]
    for j, nm in enumerate(NAMES9): res[f"LL_{nm}"] = float(ll[j])
    res["LL_sum9"] = float(np.sum(ll)); res["LL_joint"] = float(-joint[r].mean())
    t4 = js_divergence(pred, D, r); res.update({f"JS_{k}": v for k, v in t4.items()}); res["JS_mean"] = float(np.mean(list(t4.values())))
    P = pool_rows(D); y = (V[P + 1, 1] >= 2).astype(float); iv, vp = V[P, 8], V[P, 9]
    from sklearn.metrics import roc_auc_score
    po = whatif(P, iv, vp)[:, 2:].sum(1); res["pool_AUROC"] = float(roc_auc_score(y, po)); res["pool_brier"] = float(np.mean((po - y) ** 2))
    res["pool_pred"] = float(po.mean()); res["pool_obs"] = float(y.mean())
    res["pool_AUROC_fromPred"] = float(roc_auc_score(y, pred[P + 1, 1, 2:].sum(1)))
    fvp = {d: whatif(P, iv, np.full(len(P), d))[:, 2:].sum(1) for d in range(5)}; vpc = np.mean([fvp[d] for d in (1, 2, 3, 4)], 0) - fvp[0]
    fiv = {d: whatif(P, np.full(len(P), d), vp)[:, 2:].sum(1) for d in range(5)}; ivc = np.mean([fiv[d] for d in (1, 2, 3, 4)], 0) - fiv[0]
    st, s = stay_of_row(D)[P], V[P, 10]
    for g, sel in GROUPS:
        m = sel(s)
        for nm, x in (("VP", vpc), ("IV", ivc)):
            lo, hi = boot(x[m], st[m]); res[f"{nm} {g}"] = float(x[m].mean()); res[f"{nm} {g} lo"] = float(lo); res[f"{nm} {g} hi"] = float(hi)
        for nm, fl in (("VP", fvp), ("IV", fiv)):          # dose-response: each level vs none
            for d in (1, 2, 3, 4): res[f"{nm}{d} {g}"] = float((fl[d] - fl[0])[m].mean())
    if save: res["data"] = VERSION; pd.DataFrame([res]).to_csv(RESULTS / f"eval_{name}{SUFFIX}.csv", index=False)
    return res

# ------------------------------------------------------------------ tabular DBN adapters
def dbn_predictors(spec, P, K, D):
    V = D["V"]; n = len(V); alpha, prior, _ = dbn.forward(spec, P, D, K); r = next_rows(D)
    pred = np.full((n, 9, 5), np.nan); joint = np.full(n, np.nan); lj = np.zeros((len(r), K))
    fams = {f["child"]: f for f in spec if f["rows"] == "next" and f["child"] in SC}
    for j, c in enumerate(SC):
        f = fams[c]; cfg, nc = dbn.cfg_index(f, V, r); Cf = P[f["share"]]
        if f["latent"]:
            T = Cf.reshape(nc, K, 5)[cfg]; pred[r, j] = np.einsum("nh,nhk->nk", prior[r], T); lj += np.log(T[np.arange(len(r)), :, V[r, c]])
        else:
            T = Cf.reshape(nc, 5)[cfg]; pred[r, j] = T; lj += np.log(T[np.arange(len(r)), V[r, c]])[:, None]
    m = lj.max(1, keepdims=True); joint[r] = np.log((prior[r] * np.exp(lj - m)).sum(1)) + m[:, 0]
    def whatif(rows, iv, vp):
        Vm = V.copy(); Vm[rows, 8] = iv; Vm[rows, 9] = vp; r1 = rows + 1
        A, _, _ = dbn.h_trans(spec, P, D, K, r1, Vlag=Vm); pr = np.einsum("ni,nij->nj", alpha[rows], A)
        f = fams[1]; cfg, nc = dbn.cfg_index(f, V, r1, Vlag=Vm); Cf = P[f["share"]]
        return np.einsum("nh,nhk->nk", pr, Cf.reshape(nc, K, 5)[cfg]) if f["latent"] else Cf.reshape(nc, 5)[cfg]
    return pred, joint, whatif

def counting_fit():
    """Transition counting (Table 3): MIMIC-IV frequencies of the next level given the conference parent sets,
    smoothed by alpha times the marginal, with alpha chosen on a 20% split of stays."""
    f = CACHE / f"counting{SUFFIX}.pkl"
    if f.exists(): return pickle.load(open(f, "rb"))
    Dall = load("mimic_iv"); tr, va = split(Dall); pa = dbn.embc_parents(); fits = {"pas": [[p + 1 for p, _ in pa[c]] for c in SC], "count": [], "alpha": []}
    def tab(D, c):
        r = next_rows(D); V = D["V"]; k = np.ravel_multi_index([V[r - 1, p] for p, _ in pa[c]], [5] * len(pa[c])); Cn = np.zeros((5 ** len(pa[c]), 5)); np.add.at(Cn, (k, V[r, c]), 1); return Cn, k, V[r, c]
    for c in SC:
        Ct, _, yt = tab(tr, c); _, kv, yv = tab(va, c); mg = np.bincount(yt, minlength=5) / len(yt); best = None
        for a in (0.1, 0.3, 1, 3, 10, 30, 100):
            Pm = (Ct + a * mg) / (Ct.sum(1, keepdims=True) + a); ll = -np.mean(np.log(Pm[kv, yv] + EPS)); best = min(best or (np.inf, a), (ll, a))
        Ca, _, ya = tab(Dall, c); mg = np.bincount(ya, minlength=5) / len(ya); a = best[1]
        fits["count"].append((Ca + a * mg) / (Ca.sum(1, keepdims=True) + a)); fits["alpha"].append(a)
    pickle.dump(fits, open(f, "wb")); return fits

def counting_predictors(D):
    fits = counting_fit(); V = D["V"]; n = len(V); r = next_rows(D)
    pred = np.full((n, 9, 5), np.nan); joint = np.full(n, np.nan); lj = np.zeros(len(r))
    for j, c in enumerate(SC):
        pa = fits["pas"][j]; k = np.ravel_multi_index([V[r - 1, p - 1] for p in pa], [5] * len(pa)); T = fits["count"][j][k]
        pred[r, j] = T; lj += np.log(T[np.arange(len(r)), V[r, c]])
    joint[r] = lj
    def whatif(rows, iv, vp):
        return fits["count"][1][np.ravel_multi_index([V[rows, 1], iv, vp], [5, 5, 5])]
    assert fits["pas"][1] == [2, 9, 10]
    return pred, joint, whatif


# ------------------------------------------------------------------ mortality metrics (Table 4)
def ece(y, p, n_bins=N_BINS_ECE):
    edges = np.linspace(0, 1, n_bins + 1)
    tot = 0.0
    for b in range(n_bins):
        m = (p >= edges[b]) & ((p <= edges[b + 1]) if b == n_bins - 1 else (p < edges[b + 1]))
        if m.any():
            tot += m.mean() * abs(y[m].mean() - p[m].mean())
    return tot


def _auroc(y, p):
    from scipy.stats import rankdata
    r = rankdata(p); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def _ap(y, p):
    """Average precision, same step-wise definition as sklearn.average_precision_score."""
    o = np.argsort(-p, kind="mergesort"); ps, ys = p[o], y[o]
    last = np.r_[np.where(np.diff(ps) != 0)[0], len(ps) - 1]
    tps = np.cumsum(ys)[last]; fps = (last + 1) - tps
    prec = tps / (tps + fps); rec = tps / tps[-1]
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def metrics(y, p):
    y = np.asarray(y, int); p = np.clip(np.asarray(p, float), 0, 1)
    return {"AUROC": _auroc(y, p), "PRAUC": _ap(y, p), "Brier": float(np.mean((p - y) ** 2)), "ECE": ece(y, p)}


def bootstrap(y, P: dict, ref: str | None = None, b=B, seed=SEED):
    """Paired bootstrap over stays. Returns per-method metric CIs and, if ref given, differences vs ref with two-sided p."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, int); n = len(y)
    names = list(P)
    point = {k: metrics(y, P[k]) for k in names}
    draws = {k: {m: [] for m in point[k]} for k in names}
    for _ in range(b):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        for k in names:
            for m, v in metrics(y[idx], np.asarray(P[k])[idx]).items():
                draws[k][m].append(v)
    rows = []
    for k in names:
        for m in point[k]:
            d = np.array(draws[k][m])
            row = {"method": k, "metric": m, "value": point[k][m], "ci_lo": np.percentile(d, 2.5), "ci_hi": np.percentile(d, 97.5)}
            if ref and k != ref:
                diff = d - np.array(draws[ref][m])
                row["diff_vs_ref"] = point[k][m] - point[ref][m]
                row["diff_ci_lo"] = np.percentile(diff, 2.5); row["diff_ci_hi"] = np.percentile(diff, 97.5)
                p_lo = (np.sum(diff <= 0) + 1) / (len(diff) + 1); p_hi = (np.sum(diff >= 0) + 1) / (len(diff) + 1)
                row["p_vs_ref"] = min(1.0, 2 * min(p_lo, p_hi))
            rows.append(row)
    return pd.DataFrame(rows)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def calibration_intercept_slope(y, p):
    """Calibration slope (logit(y) ~ a + b*logit(p)) and calibration-in-the-large (intercept with slope fixed at 1)."""
    y = np.asarray(y, float); x = logit(np.asarray(p, float))
    def newton(X, offset):
        beta = np.zeros(X.shape[1])
        for _ in range(100):
            eta = X @ beta + offset; mu = 1 / (1 + np.exp(-eta))
            g = X.T @ (y - mu); H = (X * (mu * (1 - mu))[:, None]).T @ X
            step = np.linalg.solve(H, g); beta += step
            if np.abs(step).max() < 1e-10:
                break
        return beta
    a_large = newton(np.ones((len(y), 1)), x)[0]
    a, b = newton(np.column_stack([np.ones_like(x), x]), np.zeros_like(x))
    return {"cal_in_the_large": a_large, "cal_slope": b, "O_over_E": y.mean() / np.mean(p)}
