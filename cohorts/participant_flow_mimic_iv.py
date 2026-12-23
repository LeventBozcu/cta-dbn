"""Participant flow for the MIMIC-IV development cohort (Table S1).

The run that produced the trajectory file kept no log, so every step of the MIMIC-sepsis pipeline is recounted here
from the same processed inputs, in the order that pipeline applies them: first ICU stay of each hospital admission;
suspected infection by the Sepsis-3 rule; charted data in the extraction window spanning more than one time point;
then the exclusions for urine output above 12 L in a window, fluid above 10 L in a window, in-hospital death within
24 hours of the first window, and a SOFA score that never reaches 2.

    CTADBN_MIMIC_SEPSIS=/path/to/MIMIC-sepsis/processed_files python -m cohorts.participant_flow_mimic_iv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os

import numpy as np
import pandas as pd

from ctadbn.data import COHORT, MODELLING
from ctadbn.paths import RESULTS

D = os.environ["CTADBN_MIMIC_SEPSIS"]; print("inputs:", D, flush=True)
W, BEFORE, AFTER = 4 * 3600, 24 * 3600, 72 * 3600
rd = lambda f, **k: pd.read_csv(os.path.join(D, f), sep="|", **k)

icu = rd("icustays.csv", usecols=["stay_id"]); n_icu = icu.stay_id.nunique()
dem = rd("demog_processed.csv", usecols=["stay_id", "morta_hosp"]); dem_first = dem.groupby("stay_id").first()
ons = rd("onset.csv"); ons = ons[ons.onset_time > 0]; onset = ons.groupby("stay_id").onset_time.first()
print(f"ICU stays {n_icu:,}; first stay per admission {dem.stay_id.nunique():,}; onset rows {len(ons):,}, stays {len(onset):,}", flush=True)

# first and last charted time in the onset window, over chartevents, lab and ventilation records
lo, hi = {}, {}
def scan(fname, chunk=3_000_000):
    for c in rd(fname, usecols=["stay_id", "charttime"], chunksize=chunk):
        c = c[c.stay_id.isin(onset.index)]
        o = c.stay_id.map(onset)
        c = c[(c.charttime >= o - BEFORE) & (c.charttime < o + AFTER)]
        g = c.groupby("stay_id").charttime.agg(["min", "max"])
        for s, a, b in zip(g.index, g["min"], g["max"]):
            lo[s] = min(lo.get(s, a), a); hi[s] = max(hi.get(s, b), b)
    print(f"  scanned {fname}: {len(lo):,} stays with data so far", flush=True)
for f in ("chartevents.csv", "labu.csv", "mechvent.csv"):
    scan(f)
T = pd.DataFrame({"first": pd.Series(lo), "last": pd.Series(hi)})
T["n"] = np.ceil((T["last"] - T["first"]) / W).astype(int)
n_anydata = len(T); T = T[T.n >= 1].copy()
n_init = len(T); print(f"stays with any charted data {n_anydata:,}; with at least one 4-h window {n_init:,}", flush=True)

# urine output per window
uo = rd("uo.csv", usecols=["stay_id", "charttime", "value"]); uo = uo[uo.stay_id.isin(T.index)]
k = np.floor((uo.charttime.to_numpy() - uo.stay_id.map(T["first"]).to_numpy()) / W)
uo = uo.assign(k=k); uo = uo[(uo.k >= 0) & (uo.k < uo.stay_id.map(T["n"]))]
uo_max = uo.groupby(["stay_id", "k"]).value.sum().groupby("stay_id").max()
flag_uo = set(uo_max[uo_max > 12000].index)

# fluid per window: every entry overlapping the window, full amount
fl = rd("fluid.csv", usecols=["stay_id", "starttime", "endtime", "amount"]); fl = fl[fl.stay_id.isin(T.index)].dropna(subset=["starttime", "endtime"])
f0 = fl.stay_id.map(T["first"]).to_numpy(); nn = fl.stay_id.map(T["n"]).to_numpy()
klo = np.maximum(np.floor((fl.starttime.to_numpy() - f0) / W), 0); khi = np.minimum(np.floor((fl.endtime.to_numpy() - f0) / W), nn - 1)
ok = khi >= klo; fl, klo, khi = fl[ok], klo[ok].astype(int), khi[ok].astype(int)
rep = khi - klo + 1
ks = np.repeat(klo, rep) + (np.arange(rep.sum()) - np.repeat(np.cumsum(rep) - rep, rep))
FX = pd.DataFrame({"stay_id": np.repeat(fl.stay_id.to_numpy(), rep), "k": ks, "amount": np.repeat(fl.amount.to_numpy(), rep)})
fl_max = FX.groupby(["stay_id", "k"]).amount.sum().groupby("stay_id").max()
flag_fl = set(fl_max[fl_max > 10000].index)

# early death: in-hospital death and last window starts <= 24 h after the first
mh = dem_first.morta_hosp.reindex(T.index)
flag_ed = set(T.index[(mh == 1).to_numpy() & ((T.n - 1) * 4 <= 24).to_numpy()])

# final cohort
fin = set(pd.read_csv(os.path.join(D, "patient_timeseries_v4.csv"), usecols=["stay_id"]).stay_id.unique())
paper = {}
for nm, f in (("cohort file", COHORT["mimic_iv"]), ("modelling file", MODELLING["mimic_iv"])):
    if f.exists():
        paper[nm] = set(pd.read_csv(f, usecols=["icustayid"]).icustayid.unique())

rem = set(T.index); steps = []
for name, fl_ in (("Urine output > 12,000 mL in a 4-h window", flag_uo), ("Fluid input > 10,000 mL in a 4-h window", flag_fl),
                  ("In-hospital death, trajectory <= 24 h (possible withdrawal of care)", flag_ed)):
    out_ = rem & fl_; steps.append((name, len(out_))); rem -= out_
resid = rem - fin
steps.append(("Never SOFA >= 2 (remainder)", len(resid)))
checks = {"final stays": len(fin), "final not in step-4 set": len(fin - set(T.index)), "final flagged by steps 5-7": len(fin & (flag_uo | flag_fl | flag_ed)),
          "after steps 5-7 minus final (= SOFA step)": len(resid), **{f"{k} stays": len(v) for k, v in paper.items()},
          **{f"{k} equals final": int(v == fin) for k, v in paper.items()}}
rows = [("ICU stays (MIMIC-IV icustays)", n_icu), ("First ICU stay of each hospital admission", dem.stay_id.nunique()),
        ("Suspected infection (Sepsis-3 antibiotic-culture rule)", len(onset)), ("Any charted data within onset -24 h to +72 h", n_anydata),
        ("At least one 4-h window (more than one charted time)", n_init)]
S = pd.DataFrame(rows + [(f"Excluded: {a}", b) for a, b in steps] + [("Final cohort", len(fin))], columns=["step", "stays"])
S.to_csv(RESULTS / "flow_mimiciv.csv", index=False)
print(S.to_string(index=False)); print(checks)
