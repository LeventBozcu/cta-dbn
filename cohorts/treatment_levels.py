"""The fixed clinical treatment levels of Table 2 (Section 2.1).

    IV fluid, tonicity-equivalent mL per 4-hour window   0 | (0, 500) | [500, 1000) | [1000, 2000) | >= 2000
    vasopressor, maximum norepinephrine-equivalent rate  0 | (0, 0.08) | [0.08, 0.20) | [0.20, 0.45) | >= 0.45

The fluid steps are bolus-sized (Tang et al. 2020); the vasopressor steps are the AI Clinician rate thresholds. The
same edges are used in both cohorts and nothing is estimated from either, unlike the quartile levels of
modelling_tables.py. This writes the modelling files the model is fitted and evaluated on.

Input:  the cohort files, cache/modelling_*_fluids.csv, MIMIC-sepsis fluid.csv (CTADBN_MIMIC_SEPSIS)
Output: cache/modelling_mimic_iv.csv, cache/modelling_carevue.csv and results/treatment_levels.csv and results/levels_grid.csv

  CTADBN_MIMIC_SEPSIS=/path/to/MIMIC-sepsis/processed_files python -m cohorts.treatment_levels
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import os, time
from pathlib import Path
import numpy as np, pandas as pd
from ctadbn.paths import CACHE, DATA, RESULTS

R, OUT, C = DATA, RESULTS, CACHE
MS = Path(os.environ["CTADBN_MIMIC_SEPSIS"])      # MIMIC-sepsis processed_files/
SRT = lambda T: T.sort_values(["icustayid", "bloc"], kind="mergesort").reset_index(drop=True); W = 4 * 3600.0; t0 = time.time()
DT = 4.0; IV_EDGES = np.array([125, 250, 500]) * DT; VP_EDGES = np.array([0.08, 0.20, 0.45])
level = lambda x, e: np.where(np.asarray(x, float) > 0, 1 + np.searchsorted(e, np.asarray(x, float), side="right"), 0)
F = SRT(pd.read_csv(R / "cohort_mimic_iv.csv", usecols=["icustayid", "bloc", "input_4hourly", "max_dose_vaso", "MeanBP"]))
cache = C / "iv_volume_mimiciv.npz"
if cache.exists():
    Z = np.load(cache); assert (Z["ids"] == F.icustayid.values).all() and (Z["bloc"] == F.bloc.values).all(); step = Z["step"]
else:   # identical to B15 (harmonised AI Clinician definition)
    A = pd.read_csv(R / "patient_timeseries_v4.csv", usecols=["stay_id", "timestep", "timestamp"]).rename(columns={"stay_id": "icustayid", "timestep": "bloc"})
    F = F.merge(A, on=["icustayid", "bloc"], how="left"); assert F.timestamp.notna().all()
    fl = pd.read_csv(MS / "fluid.csv", sep="|", usecols=["stay_id", "starttime", "endtime", "rate", "tev"]); fl = fl[fl.stay_id.isin(F.icustayid.unique()) & fl.tev.notna() & (fl.tev > 0)]
    fl_s = {k: g for k, g in fl.groupby("stay_id")}; step = np.zeros(len(F)); ts = F.timestamp.to_numpy()
    for sid, rows in F.groupby("icustayid").indices.items():
        g = fl_s.get(sid)
        if g is None: continue
        b1 = ts[rows] + W; b0 = b1 - W
        s, e, v, isinf = g.starttime.to_numpy(), g.endtime.to_numpy(), g.tev.to_numpy(), (g.rate.notna() & (g.endtime > g.starttime)).to_numpy()
        vol = lambda t: np.clip((t[:, None] - s[None, isinf]) / (e[isinf] - s[isinf])[None, :], 0, 1) @ v[isinf] + (s[None, ~isinf] < t[:, None]).astype(float) @ v[~isinf]
        step[rows] = vol(b1) - vol(b0)
    np.savez(cache, ids=F.icustayid.values, bloc=F.bloc.values, step=step); print("volumes computed", f"{time.time() - t0:.0f}s", flush=True)
Cv = SRT(pd.read_csv(R / "cohort_carevue.csv", usecols=["icustayid", "bloc", "input_4hourly", "max_dose_vaso", "MeanBP"]))
rows, grid = [], []
for coh, f, T, x in (("MIMIC-IV", "mimic_iv", F, step), ("CareVue", "carevue", Cv, Cv.input_4hourly.to_numpy())):
    S = SRT(pd.read_csv(C / f"modelling_{f}_fluids.csv")); assert (S.icustayid.values == T.icustayid.values).all() and (S.bloc.values == T.bloc.values).all()
    iv, vp = level(x, IV_EDGES), level(T.max_dose_vaso, VP_EDGES); old_iv, old_vp = S.action.to_numpy() // 5, S.action.to_numpy() % 5
    hyp = T.MeanBP.to_numpy() < 65
    for nm, a, b in (("IV old (MIMIC-IV quartiles)", old_iv, None), ("IV clinical", iv, None), ("VP old (MIMIC-IV quartiles)", old_vp, None), ("VP clinical", vp, None)):
        rows.append({"cohort": coh, "coding": nm, **{f"level {k}": float(np.mean(a == k)) for k in range(5)},
                     **{f"hypotensive level {k}": float(np.mean(a[hyp] == k)) for k in range(5)}, "windows": int(len(a))})
    g = pd.crosstab(iv, vp, normalize=True).reindex(index=range(5), columns=range(5), fill_value=0.0)
    for i in range(5):
        grid.append({"cohort": coh, "IV level": i, **{f"VP {j}": float(g.loc[i, j]) for j in range(5)}})
    print(coh, "VP old==new", round(float(np.mean(old_vp == vp)), 3), "| IV old==new", round(float(np.mean(old_iv == iv)), 3), "| hypotensive windows", round(float(hyp.mean()), 3))
    S["action"] = 5 * iv + vp; S.to_csv(C / f"modelling_{f}.csv", index=False)
D = pd.DataFrame(rows); D.to_csv(OUT / "treatment_levels.csv", index=False); pd.DataFrame(grid).to_csv(OUT / "levels_grid.csv", index=False)
pd.set_option("display.width", 250); print(D.round(3).to_string(index=False)); print(pd.DataFrame(grid).round(3).to_string(index=False)); print(f"done {time.time() - t0:.0f}s")
