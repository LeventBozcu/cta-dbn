"""Table 1: characteristics of the two cohorts, and mortality by subgroup (Table S3).

Reads the modelling files and the cohort files they came from, so the counts describe exactly the stays and windows
the model was fitted and evaluated on.

  python -m cohorts.table1
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ctadbn.data import COHORT, MODELLING
from ctadbn.evaluation import calibration_intercept_slope
from ctadbn.paths import RESULTS

SL = {"MIMIC-IV (development)": MODELLING["mimic_iv"], "MIMIC-III CareVue (external validation)": MODELLING["carevue"]}
RAW = {k: COHORT[c] for k, c in zip(SL, ("mimic_iv", "carevue"))}   # window-aligned with the modelling files
def mq(x): q = np.nanpercentile(np.asarray(x, float), [50, 25, 75]); return f"{q[0]:.1f} ({q[1]:.1f}–{q[2]:.1f})"
def pct(x): return f"{100 * np.mean(x):.1f}"
rows = {}; ages = {}
for coh in SL:
    S = pd.read_csv(SL[coh]).sort_values(["icustayid", "bloc"]); R = pd.read_csv(RAW[coh]); R = R[R.icustayid.isin(S.icustayid.unique())].sort_values(["icustayid", "bloc"])
    f = R.groupby("icustayid").first(); g = S.groupby("icustayid")
    age = f.age / 365.25 if f.age.median() > 200 else f.age; ages[coh] = age
    iv, vp = S.action // 5, S.action % 5
    r = {"ICU stays": f"{S.icustayid.nunique():,}", "4-h windows": f"{len(S):,}", "Windows per stay, median (IQR)": mq(g.size()),
         "Age, years, median (IQR)": mq(age), "Female, %": pct(f.gender == 1), "Charlson index, median (IQR)": mq(f.CI),
         "First window: MAP, mmHg, median (IQR)": mq(f.MeanBP), "First window: lactate, mmol/L, median (IQR)": mq(f.Arterial_lactate),
         "First window: SOFA < 6 / 6–9 / ≥ 10, %": " / ".join(pct(v) for v in ((g.SOFA.first() <= 2), (g.SOFA.first() == 3), (g.SOFA.first() == 4))),
         "MAP < 65 mmHg in any window, %": pct(g.MeanBP.min() <= 1), "Lactate ≥ 4 mmol/L in any window, %": pct(g.Arterial_lactate.max() >= 3),
         "Windows with any IV fluid, %": pct(iv > 0), "Windows with any vasopressor, %": pct(vp > 0), "In-hospital death, %": pct(g.hosp_mort.first() == 1)}
    rows[coh] = r
T = pd.DataFrame(rows); T.index.name = "Characteristic"; T.to_csv(RESULTS / "table1_cohorts.csv"); print(T.to_string())
# mortality by subgroup, CareVue
P = pd.read_csv(RESULTS / "mortality_predictions_carevue.csv").set_index("icustayid"); coh = "MIMIC-III CareVue (external validation)"
S = pd.read_csv(SL[coh]).sort_values(["icustayid", "bloc"]); R = pd.read_csv(RAW[coh]); f = R[R.icustayid.isin(P.index)].groupby("icustayid").first()
age = ages[coh].reindex(P.index); sex = f.gender.reindex(P.index); sofa_last = S.groupby("icustayid").SOFA.last().reindex(P.index)
M = {"CTA-DBN": "CTA-DBN", "LR": "LR", "GBDT": "GBDT"}
grp = {"All": np.ones(len(P), bool), "Female": (sex == 1).to_numpy(), "Male": (sex == 0).to_numpy(), "Age < 65": (age < 65).to_numpy(),
       "Age ≥ 65": (age >= 65).to_numpy(), "Last-window SOFA < 6": (sofa_last <= 2).to_numpy(), "Last-window SOFA ≥ 6": (sofa_last >= 3).to_numpy()}
out = []
for gname, m in grp.items():
    y = P.y.to_numpy()[m]
    for mod, col in M.items():
        p = P[col].to_numpy()[m]; cs = calibration_intercept_slope(y, p)["cal_slope"]
        out.append(dict(subgroup=gname, model=mod, n=int(m.sum()), deaths=int(y.sum()), AUROC=roc_auc_score(y, p), O_over_E=y.mean() / p.mean(), cal_slope=cs))
O = pd.DataFrame(out); O.to_csv(RESULTS / "table1_subgroups.csv", index=False)
print(O.pivot_table(index=["subgroup", "n", "deaths"], columns="model", values="AUROC").round(3).to_string())
print(O[O.model == "CTA-DBN"][["subgroup", "O_over_E", "cal_slope"]].round(2).to_string(index=False))
