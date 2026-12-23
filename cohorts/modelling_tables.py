"""Discretise both cohorts into the levels of Table 2 (Section 2.1).

Every variable is cut at the thresholds of Table 2 and stored as a level 0-4; the two treatments are packed into one
`action` column, 5 x IV level + vasopressor level. The treatment levels here are the quartiles of the non-zero
MIMIC-IV doses, carried over to CareVue; treatment_levels.py replaces them with the fixed clinical levels of Table 2.

Input:  data/cohort_mimic_iv.csv, data/cohort_carevue.csv
Output: cache/modelling_mimic_iv_base.csv, cache/modelling_carevue_base.csv

  python -m cohorts.modelling_tables
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from ctadbn.paths import CACHE, DATA

INF = np.inf
EDGES = {"SOFA": [0, 2, 4, 6, 10, INF], "Arterial_lactate": [0, 1, 2, 4, 6, INF], "MeanBP": [0, 55, 65, 75, 90, INF],
         "PaO2_FiO2": [0, 100, 200, 300, 400, INF], "Creatinine": [0, 1.2, 2, 3.5, 5, INF], "Platelets_count": [0, 20, 50, 100, 150, INF],
         "GCS": [0, 6, 10, 13, 15, INF], "Bilirubin": [0, 1.2, 2, 6, 12, INF], "age": [0, 20, 40, 60, 80, INF], "CI": [0, 1, 3, 5, 7, INF]}
BAL_EDGES = [-INF, 0, 1000, 2000, 3000, INF]

def disc0(x, edges):
    """Level of x: [e_k, e_k+1), the last level closed; values outside the range and missing values give level 0."""
    x = np.asarray(x, float); e = np.asarray(edges, float)
    b = np.searchsorted(e, x, side="right")            # 1..len(e)
    b = np.where(x == e[-1], len(e) - 1, b)
    b = np.where((x < e[0]) | (x > e[-1]) | np.isnan(x), 1, b)
    return (b - 1).astype(int)

def rank_levels(x, n=5):
    """Treatment levels as quartiles of the non-zero doses in this cohort."""
    x = np.asarray(x, float); out = np.zeros(len(x), int); pos = x > 0
    r = rankdata(x[pos]) / pos.sum()
    out[pos] = np.floor(r * (n - 1) + 1 - 1e-8).astype(int)
    return out

def fixed_levels(x, ref_x, ref_lev):
    """Treatment levels of one cohort carried over to another: x <= max(reference dose at level k) gives level k."""
    x = np.asarray(x, float); out = np.zeros(len(x), int); pos = x > 0
    upper = [ref_x[ref_lev == k].max() for k in (1, 2, 3)]
    out[pos] = 1 + np.searchsorted(np.asarray(upper), x[pos], side="left")
    return np.minimum(out, 4), upper

def build(T, bal_edges, iv=None, vp=None):
    """One discretised modelling table."""
    SL = pd.DataFrame({"icustayid": T.icustayid, "bloc": T.bloc, "mortality_90d": T.mortality_90d})
    for c in ["SOFA", "Arterial_lactate", "MeanBP", "PaO2_FiO2", "Creatinine", "Platelets_count"]:
        SL[c] = disc0(T[c], EDGES[c])
    SL["GCS"] = disc0(T.GCS, EDGES["GCS"]); SL["Bilirubin"] = disc0(T.bilirubin, EDGES["Bilirubin"])
    SL["Cumulative_Fluid_Balance"] = disc0(T.balance, bal_edges)
    SL["age"] = disc0(T.age, EDGES["age"]); SL["CI"] = disc0(T.CI, EDGES["CI"]); SL["gender"] = T.gender
    SL["qSOFA"] = ((T.SysBP < 100).astype(int) + (T.RR > 20).astype(int) + (T.GCS <= 14).astype(int))
    iv = rank_levels(T.input_4hourly) if iv is None else iv
    vp = rank_levels(T.max_dose_vaso) if vp is None else vp
    SL["action"] = 5 * iv + vp
    return SL



if __name__ == "__main__":
    T4 = pd.read_csv(DATA / "cohort_mimic_iv.csv").sort_values(["icustayid", "bloc"], kind="mergesort").reset_index(drop=True)
    T3 = pd.read_csv(DATA / "cohort_carevue.csv").sort_values(["icustayid", "bloc"], kind="mergesort").reset_index(drop=True)
    iv4, vp4 = rank_levels(T4.input_4hourly), rank_levels(T4.max_dose_vaso)
    iv3, e_iv = fixed_levels(T3.input_4hourly, T4.input_4hourly.to_numpy(float), iv4)
    vp3, e_vp = fixed_levels(T3.max_dose_vaso, T4.max_dose_vaso.to_numpy(float), vp4)
    for name, T, iv, vp in (("mimic_iv", T4, iv4, vp4), ("carevue", T3, iv3, vp3)):
        S = build(T, BAL_EDGES, iv, vp)
        S.to_csv(CACHE / f"modelling_{name}_base.csv", index=False)
        print(f"{name}: {len(S):,} windows")
    print("MIMIC-IV level upper edges  IV (mL per 4 h):", np.round(e_iv, 1), " vasopressor (ug/kg/min):", np.round(e_vp, 3))
