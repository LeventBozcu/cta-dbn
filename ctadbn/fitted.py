"""Load the fitted model and use it (Sections 2.2 and 2.4).

    from ctadbn import fitted
    M = fitted.load()                               # tables, structure and mortality node
    D, T = fitted.prepare(df)                       # df: a modelling file, one row per stay and 4-hour window
    alpha, prior = fitted.filter_posterior(M, D)    # P(H_t | x_1:t) and P(H_t | x_1:t-1, a_1:t-1) per row
    pred = fitted.one_step(M, D, alpha, prior)      # (rows, 9, 5) next-window distribution of each state variable
    pmap = fitted.whatif(M, D, alpha, rows, iv, vp) # (len(rows), 5) next-window MAP under a set treatment, Eq. (5)
    risk = fitted.mortality(M, D, T, alpha)         # in-hospital death risk per stay, Eq. (3)

Needs model/cta_dbn_final.npz and model/mortality_node.npz; no patient-level data is stored in either.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from . import dbn
from .paths import MODEL

STATE = ["Arterial_lactate", "MeanBP", "PaO2_FiO2", "Creatinine", "Platelets_count", "GCS", "Bilirubin", "Cumulative_Fluid_Balance", "SOFA"]
SC = dbn.STATE_COLS

IV_EDGES_ML_PER_4H = (500.0, 1000.0, 2000.0)   # 125 / 250 / 500 mL per hour x 4 h (Tang et al. 2020; Sun & Tang 2025)
VP_EDGES_UG_KG_MIN = (0.08, 0.20, 0.45)        # max norepinephrine-equivalent rate in the window

def action_code(iv_ml_per_4h, vp_ug_kg_min):
    """Treatment levels of Table 2 from raw doses. IV level: 0 none | 1 (0, 500) | 2 [500, 1000) | 3 [1000, 2000) | 4 >= 2000 mL (tonicity-equivalent volume in the 4-h window).
    VP level: 0 none | 1 (0, 0.08) | 2 [0.08, 0.20) | 3 [0.20, 0.45) | 4 >= 0.45 ug/kg/min. Returns 5 * IV level + VP level."""
    lv = lambda x, e: np.where(np.asarray(x, float) > 0, 1 + np.searchsorted(e, np.asarray(x, float), side="right"), 0)
    return 5 * lv(iv_ml_per_4h, IV_EDGES_ML_PER_4H) + lv(vp_ug_kg_min, VP_EDGES_UG_KG_MIN)

def load(folder=MODEL):
    Z = np.load(Path(folder) / "cta_dbn_final.npz", allow_pickle=True); J = json.loads(str(Z["spec_json"]))
    spec = dbn.spec_from({int(k): [tuple(x) for x in v] for k, v in J["parents_next"].items()}, {int(k): v for k, v in J["latent_next"].items()},
                          [tuple(x) for x in J["trans_obs"]])
    P = {k[5:]: Z[k] for k in Z.files if k.startswith("cpt__")}; N = np.load(Path(folder) / "mortality_node.npz", allow_pickle=True)
    return dict(spec=spec, P=P, K=int(Z["K"]), node=dict(theta=N["theta"], feats=list(N["feats"])), meta=json.loads(str(Z["meta_json"])))

def prepare(df):
    """A modelling file to the row layout of dbn.py, with the previous window's levels in columns 13-23."""
    T = df.sort_values(["icustayid", "bloc"], kind="mergesort").reset_index(drop=True); V = np.zeros((len(T), 13), int)
    for i, c in enumerate(STATE[:8]): V[:, i] = T[c]
    V[:, 8], V[:, 9], V[:, 10] = T.action // 5, T.action % 5, T.SOFA
    V[:, 12] = np.clip(T.age, 0, 4) + 5 * np.clip(T.gender, 0, 1) + 10 * np.clip(T.CI, 0, 4)
    idv, blk = T.icustayid.to_numpy(), T.bloc.to_numpy(); new = np.r_[True, (idv[1:] != idv[:-1]) | (np.diff(blk) != 1)]
    start = np.where(new)[0]
    prev = np.full((len(V), 11), 5, V.dtype); nf = np.where(~new)[0]; prev[nf] = V[nf - 1][:, SC + [8, 9]]   # cols 13-21: each state at t-1; 22-23: IV, VP at t-1 (5 = none)
    V = np.concatenate([V, prev], 1)
    return dict(V=V, seg=np.cumsum(new) - 1, start=start, L=np.diff(np.r_[start, len(T)])), T

def filter_posterior(M, D):
    alpha, prior, _ = dbn.forward(M["spec"], M["P"], D, M["K"]); return alpha, prior

def _fams(M): return {f["child"]: f for f in M["spec"] if f["rows"] == "next" and f["child"] in SC}

def one_step(M, D, alpha, prior):
    V, K = D["V"], M["K"]; first = np.zeros(len(V), bool); first[D["start"]] = True; r = np.where(~first)[0]
    pred = np.full((len(V), 9, 5), np.nan)
    for j, c in enumerate(SC):
        f = _fams(M)[c]; cfg, nc = dbn.cfg_index(f, V, r); Cf = M["P"][f["share"]]
        pred[r, j] = np.einsum("nh,nhk->nk", prior[r], Cf.reshape(nc, K, 5)[cfg]) if f["latent"] else Cf.reshape(nc, 5)[cfg]
    return pred

def whatif(M, D, alpha, rows, iv, vp):
    """rows must not be the last window of their segment; returns the MAP bin distribution of the next window."""
    V, K = D["V"], M["K"]; Vm = V.copy(); Vm[rows, 8] = iv; Vm[rows, 9] = vp; r1 = np.asarray(rows) + 1
    A, _, _ = dbn.h_trans(M["spec"], M["P"], D, K, r1, Vlag=Vm); pr = np.einsum("ni,nij->nj", alpha[rows], A)
    f = _fams(M)[1]; cfg, nc = dbn.cfg_index(f, V, r1, Vlag=Vm); Cf = M["P"][f["share"]]
    return np.einsum("nh,nhk->nk", pr, Cf.reshape(nc, K, 5)[cfg]) if f["latent"] else Cf.reshape(nc, 5)[cfg]

NODE = {"SC": "Creatinine", "GCS": "GCS", "SOFA": "SOFA", "AL": "Arterial_lactate", "MAP": "MeanBP", "PF": "PaO2_FiO2", "PC": "Platelets_count",
        "TB": "Bilirubin", "CFB": "Cumulative_Fluid_Balance"}
def mortality(M, D, T, alpha):
    last = T.groupby("icustayid").tail(1).index.to_numpy(); L = T.loc[last]; q = alpha[last]
    val = lambda f: (L.action % 5 if f == "VP" else L.action // 5 if f == "IV" else L[NODE[f]]).to_numpy()
    cols = [val(f) == l for f in M["node"]["feats"] for l in range(1, 5)]
    age, sex, cci = np.clip(L.age, 0, 4).to_numpy(), np.clip(L.gender, 0, 1).to_numpy(), np.clip(L.CI, 0, 4).to_numpy()
    cols += [age == l for l in range(1, 5)] + [sex == 1] + [cci == l for l in range(1, 5)]
    Phi = np.column_stack(cols).astype(float); th = M["node"]["theta"]; d = Phi.shape[1]
    base = th[0] + Phi @ th[1:1 + d]; gam = np.r_[0.0, th[1 + d:]]
    return pd.Series((q * expit(base[:, None] + gam[None, :])).sum(1), index=L.icustayid.to_numpy(), name="risk_in_hospital_death")
