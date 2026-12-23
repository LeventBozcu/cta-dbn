"""In-hospital mortality from the last window (Section 2.2, Eq. 3).

R depends on the filtered latent state of a stay's last window, the levels recorded in that window and the baseline
covariates:  P(R = 1 | x_1:T) = sum_h P(H_T = h | x_1:T) sigmoid(b0 + beta . phi(x_T, b) + gamma_h).
The transition model is held fixed; only this node is fitted, by EM over h with ridge-penalised Newton M-steps.
"""
import glob
import json
import pickle

import numpy as np
import pandas as pd
from scipy.special import expit

from . import dbn
from .data import COHORT, MODELLING
from .paths import CACHE, SPECS

K = 8
INPUTS = ["AL", "MAP", "PF", "SC", "PC", "GCS", "TB", "CFB", "IV", "VP", "SOFA"]   # last-window levels in Eq. (3)
SEVERITY = {"mimic_iv": "severity_scores_mimic_iv.csv", "carevue": "severity_scores_carevue.csv"}


def cohort(which):
    """Stay ids, the last window's levels and the in-hospital death label of one cohort."""
    ids, ev = terminal_evidence(MODELLING[which], COHORT[which].parent / SEVERITY[which])
    ev = {k: np.asarray(v, int) for k, v in ev.items()}
    b = ev["B"]; ev["AGE"], ev["SEX"], ev["CCI"] = b % 5, (b // 5) % 2, b // 10
    return ids.icustayid.to_numpy(), ev, ids.hosp_mort.astype(int).to_numpy()


def terminal_evidence(sl_csv, sev_csv):
    """Last window of each stay, joined to the in-hospital death label and read into the node's inputs."""
    T = pd.read_csv(sl_csv).sort_values(["icustayid", "bloc"], kind="mergesort")
    T = T.groupby("icustayid", as_index=False).tail(1).drop(columns=["hosp_mort"], errors="ignore")
    M = pd.read_csv(sev_csv); idc = [c for c in ("icustayid", "icustay_id", "stay_id") if c in M.columns][0]
    T = T.merge(M.rename(columns={idc: "icustayid"})[["icustayid", "hosp_mort"]], on="icustayid", how="inner")
    T = T[~T.hosp_mort.isna()].reset_index(drop=True)
    a = T.action.to_numpy()
    ev = {"SC": T.Creatinine.to_numpy(), "GCS": T.GCS.to_numpy(), "VP": a % 5, "IV": a // 5, "SOFA": T.SOFA.to_numpy(),
          "AL": T.Arterial_lactate.to_numpy(), "MAP": T.MeanBP.to_numpy(), "PF": T.PaO2_FiO2.to_numpy(), "PC": T.Platelets_count.to_numpy(),
          "TB": T.Bilirubin.to_numpy(), "CFB": T.Cumulative_Fluid_Balance.to_numpy(),
          "B": (T.age + 5 * T.gender + 10 * T.CI).to_numpy().astype(int)}
    return T[["icustayid", "hosp_mort"]], ev


def final_dbn(tag="final", K=K, seed=None):
    """The fitted transition model: the EM start with the highest training log-likelihood unless seed is given."""
    fs = sorted(glob.glob(str(CACHE / f"fit_{tag}_K{K}_s*.pkl"))); best = None
    for f in fs:
        S = pickle.load(open(f, "rb"))
        if S["done"] and (best is None or S["LL"][-1] > best[1]["LL"][-1]): best = (f, S)
    if seed is not None: f = CACHE / f"fit_{tag}_K{K}_s{seed}.pkl"; best = (str(f), pickle.load(open(f, "rb")))
    J = json.load(open(SPECS / f"spec_{tag}.json")); pn = {int(k): [tuple(x) for x in v] for k, v in J["parents_next"].items()}
    spec = dbn.spec_from(pn, {int(k): v for k, v in J["latent_next"].items()}, [tuple(x) for x in J["trans_obs"]])
    return spec, best[1]["P"], best[0], best[1]["LL"][-1]


def all_segments(csv):
    """Rows as data.load_data, but keeping one-window segments so that every stay has a last-window posterior."""
    T = pd.read_csv(csv).sort_values(["icustayid", "bloc"], kind="mergesort").reset_index(drop=True)
    V = np.zeros((len(T), 13), int)
    for i, c in enumerate(["Arterial_lactate", "MeanBP", "PaO2_FiO2", "Creatinine", "Platelets_count", "GCS", "Bilirubin", "Cumulative_Fluid_Balance"]): V[:, i] = T[c]
    V[:, 8], V[:, 9], V[:, 10] = T.action // 5, T.action % 5, T.SOFA
    V[:, 12] = np.clip(T.age, 0, 4) + 5 * np.clip(T.gender, 0, 1) + 10 * np.clip(T.CI, 0, 4)
    idv, blk = T.icustayid.to_numpy(), T.bloc.to_numpy(); new = np.r_[True, (idv[1:] != idv[:-1]) | (np.diff(blk) != 1)]
    seg = np.cumsum(new) - 1; start = np.where(new)[0]; L = np.diff(np.r_[start, len(T)])
    prev = np.full((len(V), 11), 5, int); nf = np.where(~new)[0]; prev[nf] = V[nf - 1][:, [0, 1, 2, 3, 4, 5, 6, 7, 10, 8, 9]]   # own history (t-1)
    V = np.concatenate([V, prev], 1)
    return dict(V=V, seg=seg, start=start, L=L), T

def terminal_posterior(spec, P, csv, K=K):
    """P(H_T | the whole stay) for every stay in a modelling file."""
    D, T = all_segments(csv); alpha, _, _ = dbn.forward(spec, P, D, K)
    last = T.groupby("icustayid").tail(1).index.to_numpy(); return pd.DataFrame(alpha[last], index=T.icustayid.to_numpy()[last])

def design(feats, ev, rB=True):
    """Indicator matrix phi(x_T, b): levels 1-4 of each named input, then age, sex and the Charlson index."""
    cols = [ev[f] == l for f in feats for l in range(1, 5)]
    if rB: cols += [ev["AGE"] == l for l in range(1, 5)] + [ev["SEX"] == 1] + [ev["CCI"] == l for l in range(1, 5)]
    return np.column_stack(cols).astype(float)

def fit_node(Phi, q, y, lam=1.0, iters=200, tol=1e-7, K=K):
    """EM over the latent state with ridge-penalised Newton M-steps; returns the packed coefficients."""
    n, d = Phi.shape; D1 = np.hstack([np.ones((n, 1)), Phi]); Xe = np.vstack([np.hstack([D1, np.tile(np.eye(K)[h, 1:], (n, 1))]) for h in range(K)])
    th = np.zeros(1 + d + K - 1); pen = np.r_[0.0, np.full(d + K - 1, lam)]; prev = -np.inf
    for it in range(iters):
        p = expit(Xe @ th).reshape(K, n).T; lik = q * np.where(y[:, None] == 1, p, 1 - p); tot = lik.sum(1); ll = np.log(tot).sum()
        W = (lik / tot[:, None]).T.ravel(); mu = expit(Xe @ th); te = np.tile(y, K)
        g = Xe.T @ (W * (te - mu)) - pen * th; Hs = (Xe * (W * mu * (1 - mu))[:, None]).T @ Xe + np.diag(pen); th = th + np.linalg.solve(Hs, g)
        if abs(ll - prev) < tol * abs(ll): break
        prev = ll
    return th

def predict_node(th, Phi, q):
    """Risk of in-hospital death per stay."""
    n = len(Phi); D1 = np.hstack([np.ones((n, 1)), Phi]); d = Phi.shape[1]
    base = D1 @ th[:1 + d]; gam = np.r_[0.0, th[1 + d:]]; return (q * expit(base[:, None] + gam[None, :])).sum(1)
