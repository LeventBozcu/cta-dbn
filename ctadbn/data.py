"""Cohort files, modelling files and the row layout they are read into (Section 2.1).

A modelling file has one row per ICU stay and 4-hour window, with every variable already discretised to levels 0-4
(Table 2) and the two treatments packed into one `action` column, 5 x IV level + vasopressor level. load() turns it
into the matrix the model works on: one row per window, the columns listed in dbn.py, with stays split into
contiguous segments. CTADBN_DATA selects which modelling file is read:
    main (default)  state and treatment of the same window, as in the paper
    nextwindow      each state paired with the next window's treatment (Fig. S3)
    samewindow      the same rows as nextwindow with the original pairing, so that the two are scored on one set
"""
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd

from . import dbn
from .paths import CACHE, DATA as DATA_DIR

VERSION = os.environ.get("CTADBN_DATA", "main")
SUFFIX = "" if VERSION == "main" else f"_{VERSION}"
MODELLING = {c: CACHE / f"modelling_{c}{SUFFIX}.csv" for c in ("mimic_iv", "carevue")}
COHORT = {c: DATA_DIR / f"cohort_{c}.csv" for c in ("mimic_iv", "carevue")}

SC = dbn.STATE_COLS                                    # columns of the nine state variables
NAMES9 = ["AL", "MAP", "PF", "SC", "PC", "GCS", "TB", "CFB", "SOFA"]
STATE_COLUMNS = ["Arterial_lactate", "MeanBP", "PaO2_FiO2", "Creatinine", "Platelets_count", "GCS", "Bilirubin",
                 "Cumulative_Fluid_Balance"]
GROUPS = (("SOFA 0-2", lambda s: s <= 2), ("SOFA 3", lambda s: s == 3), ("SOFA 4", lambda s: s == 4))
EPS = 1e-12


def load_data(csv):
    """One modelling file to {V, seg, start, L, icustayid}; segments shorter than two windows are dropped."""
    CACHE.mkdir(parents=True, exist_ok=True)
    st = os.stat(csv); tag = hashlib.md5(f"{csv}{st.st_size}{st.st_mtime}".encode()).hexdigest()[:10]
    cf = CACHE / f"cases_{Path(csv).stem}_{tag}.npz"
    if cf.exists():
        Z = np.load(cf); return {k: Z[k] for k in Z.files}
    T = pd.read_csv(csv).sort_values(["icustayid", "bloc"], kind="mergesort").reset_index(drop=True)
    V = np.zeros((len(T), 13), int)
    for i, c in enumerate(STATE_COLUMNS + [None, None, "SOFA"]):
        if c is None: continue
        x = T[c].to_numpy(float); x = x - 1 if (x.min() >= 1 and x.max() <= 5) else x
        V[:, i] = x
    a = T.action.to_numpy(float); a = a - 1 if (a.min() >= 1 and a.max() <= 25) else a
    V[:, 8], V[:, 9] = np.floor(a / 5), np.mod(a, 5)
    def b0(c, K):
        v = T[c].to_numpy(float); v = v - 1 if v.min() >= 1 else v; return np.clip(v, 0, K - 1)
    V[:, 12] = b0("age", 5) + 5 * b0("gender", 2) + 10 * b0("CI", 5)
    assert V[:, :11].min() >= 0 and V[:, :8].max() <= 4 and V[:, 10].max() <= 4
    idv, blk = T.icustayid.to_numpy(), T.bloc.to_numpy()
    newseg = np.r_[True, (idv[1:] != idv[:-1]) | (np.diff(blk) != 1)]
    seg = np.cumsum(newseg) - 1
    L = np.bincount(seg); keep = L[seg] >= 2
    V, seg, idv = V[keep], seg[keep], idv[keep]
    _, seg = np.unique(seg, return_inverse=True)
    start = np.r_[0, np.where(np.diff(seg) != 0)[0] + 1]; L = np.diff(np.r_[start, len(seg)])
    D = dict(V=V, seg=seg, start=start, L=L, icustayid=idv[start])
    np.savez(cf, **D); return D


def load(which):
    """Rows of one cohort ("mimic_iv" or "carevue"), with the previous window's levels added as columns 13-23."""
    D = load_data(str(MODELLING[which]))
    V = D["V"]; first = np.zeros(len(V), bool); first[D["start"]] = True
    prev = np.full((len(V), 11), 5, V.dtype); nf = np.where(~first)[0]
    prev[nf] = V[nf - 1][:, SC + [8, 9]]
    D = dict(D); D["V"] = np.concatenate([V, prev], 1)
    return D


def subset(D, segmask):
    keep = segmask[D["seg"]]; V = D["V"][keep]; seg = np.unique(D["seg"][keep], return_inverse=True)[1]
    start = np.r_[0, np.where(np.diff(seg) != 0)[0] + 1]; L = np.diff(np.r_[start, len(seg)])
    return dict(V=V, seg=seg, start=start, L=L, icustayid=D["icustayid"][segmask])

def split(D, frac=0.2, seed=0):
    st = np.unique(D["icustayid"]); va = set(np.random.default_rng(seed).choice(st, int(len(st) * frac), replace=False))
    m = np.array([s in va for s in D["icustayid"]]); return subset(D, ~m), subset(D, m)

def next_rows(D):
    first = np.zeros(len(D["V"]), bool); first[D["start"]] = True; return np.where(~first)[0]

def pool_rows(D, min_seg=12):
    L = D["L"][D["seg"]]; last = np.zeros(len(D["V"]), bool); last[D["start"] + D["L"] - 1] = True
    return np.where((L >= min_seg) & ~last & (D["V"][:, 1] <= 1))[0]

def stay_of_row(D): return D["icustayid"][D["seg"]]

def boot(vals, stays, B=500):
    u, inv = np.unique(stays, return_inverse=True); cnt = np.bincount(inv).astype(float)
    W = np.stack([np.bincount(np.random.default_rng(1 + b).integers(0, len(u), len(u)), minlength=len(u)) for b in range(B)]).astype(float)
    return np.percentile((W @ np.bincount(inv, weights=vals)) / (W @ cnt), [2.5, 97.5])
