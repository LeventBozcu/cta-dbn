"""One fluid definition for both cohorts (Section 2.1, Supplementary Section S1.1).

MIMIC-sepsis counts the full amount of every entry that overlaps a window, so an infusion spanning three windows is
counted three times, without tonicity correction. The volume per window is recomputed here with the AI Clinician
definition used for CareVue: infusions are prorated over the windows they span, boluses fall in the window that
contains their start time, and the fluid balance is the running sum of input minus urine output over the trajectory.

Input:  the cohort files, cache/modelling_*_sofa.csv, MIMIC-sepsis fluid.csv (CTADBN_MIMIC_SEPSIS)
Output: cache/modelling_*_fluids.csv and results/fluid_*.csv

  CTADBN_MIMIC_SEPSIS=/path/to/MIMIC-sepsis/processed_files python -m cohorts.harmonise_fluids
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
# ---------------- MIMIC-IV windows
F = SRT(pd.read_csv(R / "cohort_mimic_iv.csv"))
A = pd.read_csv(R / "patient_timeseries_v4.csv", usecols=["stay_id", "timestep", "timestamp", "uo_total", "uo_step"]).rename(columns={"stay_id": "icustayid", "timestep": "bloc"})
F = F.merge(A, on=["icustayid", "bloc"], how="left"); assert F.timestamp.notna().all()
ft = F.groupby("icustayid").timestamp.transform("min"); assert np.allclose((F.timestamp - ft) / W, F.bloc - F.groupby("icustayid").bloc.transform("min")), "windows not contiguous"
fl = pd.read_csv(MS / "fluid.csv", sep="|", usecols=["stay_id", "starttime", "endtime", "rate", "tev"]); fl = fl[fl.stay_id.isin(F.icustayid.unique()) & fl.tev.notna() & (fl.tev > 0)]
pre = pd.read_csv(MS / "preadm_fluid.csv", sep="|").set_index("stay_id").inputpreadm
print("loaded", len(fl), "fluid entries", f"{time.time() - t0:.0f}s", flush=True)
inf = fl.rate.notna() & (fl.endtime > fl.starttime)
fl_s = {k: g for k, g in fl.groupby("stay_id")}; step = np.zeros(len(F)); cum = np.zeros(len(F))
idx = F.groupby("icustayid").indices
for sid, rows in idx.items():
    b1 = F.timestamp.to_numpy()[rows] + W; b0 = b1 - W; g = fl_s.get(sid)
    if g is None: step[rows] = 0; cum[rows] = pre.get(sid, 0.0); continue
    s, e, v, isinf = g.starttime.to_numpy(), g.endtime.to_numpy(), g.tev.to_numpy(), (g.rate.notna() & (g.endtime > g.starttime)).to_numpy()
    def vol(t):            # fluid given up to time t (n_windows,)
        fi = np.clip((t[:, None] - s[None, isinf]) / (e[isinf] - s[isinf])[None, :], 0, 1) @ v[isinf]
        bo = (s[None, ~isinf] < t[:, None]).astype(float) @ v[~isinf]
        return fi + bo
    V1, V0 = vol(b1), vol(b0); step[rows] = V1 - V0; cum[rows] = pre.get(sid, 0.0) + V1
F["input_4hourly_new"], F["input_total_new"] = step, cum; F["balance_aic"] = cum - F.uo_total
F["balance_new"] = (F.input_4hourly_new - F.uo_step).groupby(F.icustayid).cumsum()
print("windows done", f"{time.time() - t0:.0f}s", flush=True)
# ---------------- binning (one rule)
Cv = SRT(pd.read_csv(R / "cohort_carevue.csv"))
Bs = pd.read_csv(R / "carevue_raw_with_times.csv", usecols=["m:icustayid", "step", "o:input_4hourly", "o:output_4hourly"])
Bs.columns = [c.split(":")[-1] for c in Bs.columns]; Bs = Bs.sort_values(["icustayid", "step"]); Bs["bal"] = (Bs.input_4hourly - Bs.output_4hourly).groupby(Bs.icustayid).cumsum()
Cv = Cv.merge(Bs.rename(columns={"step": "bloc"})[["icustayid", "bloc", "bal"]].astype({"icustayid": "int64"}), on=["icustayid", "bloc"], how="left"); assert Cv.bal.notna().all()
Cv["balance_new"] = Cv.bal
pos = F.input_4hourly_new[F.input_4hourly_new > 0]; edges = pos.quantile([.25, .5, .75]).to_numpy()
iv_level = lambda x: np.where(x > 0, 1 + np.searchsorted(edges, x, side="right"), 0)
cfb_bin = lambda ml: np.digitize(ml / 1000.0, [0, 1, 2, 3])
# check: the paper's CareVue IV levels = MIMIC-IV (paper definition) quartile edges carried over
old_edges = F.input_4hourly[F.input_4hourly > 0].quantile([.25, .5, .75]).to_numpy()
S_cv = SRT(pd.read_csv(C / "modelling_carevue_base.csv", usecols=["icustayid", "bloc", "action"]))
carried = np.where(Cv.input_4hourly > 0, 1 + np.searchsorted(old_edges, Cv.input_4hourly, side="right"), 0)
rows = []
for nm, x, b, ivl, cfb in (("MIMIC-IV paper definition", F.input_4hourly, F.balance, None, None), ("MIMIC-IV harmonised", F.input_4hourly_new, F.balance_new, None, None),
                           ("CareVue paper (AI Clinician cumulative balance)", Cv.input_4hourly, Cv.balance, None, None), ("CareVue harmonised", Cv.input_4hourly, Cv.balance_new, None, None)):
    nz = x[x > 0]; xv = x.to_numpy(); cb = cfb_bin(b.to_numpy())
    lv = np.where(xv > 0, 1 + np.searchsorted(old_edges if 'paper' in nm else edges, xv, side='right'), 0)   # each definition with its own edges
    rows.append({"cohort / definition": nm, "zero-fluid windows": float(np.mean(x == 0)), "non-zero median mL/4h": float(nz.median()), "non-zero p25": float(nz.quantile(.25)),
                 "non-zero p75": float(nz.quantile(.75)), "balance median L": float(b.median() / 1000), "balance p10 L": float(b.quantile(.1) / 1000), "balance p90 L": float(b.quantile(.9) / 1000),
                 **{f"IV level {k}": float(np.mean(lv == k)) for k in range(5)}, **{f"CFB bin {k}": float(np.mean(cb == k)) for k in range(5)}})
D = pd.DataFrame(rows); D.to_csv(OUT / "fluid_fluid_definitions.csv", index=False)
pd.set_option("display.width", 250); print(D.round(3).T.to_string())
print("harmonised IV edges (mL/4h):", np.round(edges, 1), "| paper edges:", np.round(old_edges, 1),
      "| paper CareVue IV level == MIMIC-IV paper edges carried over:", round(float(np.mean(carried == S_cv.action // 5)), 3))
# ---------------- write the final SL files
for coh, f, T, x, b in (("iv", "mimic_iv", F, F.input_4hourly_new, F.balance_new), ("cv", "carevue", Cv, Cv.input_4hourly, Cv.balance_new)):
    S = SRT(pd.read_csv(C / f"modelling_{f}_sofa.csv")); assert (S.icustayid.values == T.icustayid.values).all() and (S.bloc.values == T.bloc.values).all()
    lv = iv_level(x.to_numpy()); S["action"] = 5 * lv + S.action % 5; S["Cumulative_Fluid_Balance"] = cfb_bin(b.to_numpy())
    S.to_csv(C / f"modelling_{f}_fluids.csv", index=False); print(coh, "written; IV level changed", f"{np.mean(lv != pd.read_csv(C / f'modelling_{f}_sofa.csv', usecols=['action']).action.to_numpy() // 5):.3f}")
pd.DataFrame({"edge": ["IV q25", "IV q50", "IV q75"], "mL_per_4h": edges}).to_csv(OUT / "fluid_iv_edges.csv", index=False); print(f"done {time.time() - t0:.0f}s")
