"""Table S3: mortality by subgroup, with intervals.

Stay-level bootstrap within each subgroup (1,000 resamples), the same resamples for every model, so the differences
against CTA-DBN are paired. Subgroups follow the rules of cohorts/table1.py.

  python -m evaluation.subgroups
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

B, SEED = 1000, 2026
SL, RAW = MODELLING["carevue"], COHORT["carevue"]
P = pd.read_csv(RESULTS / "mortality_predictions_carevue.csv").set_index("icustayid")
S = pd.read_csv(SL).sort_values(["icustayid", "bloc"]); R = pd.read_csv(RAW)
R = R[R.icustayid.isin(S.icustayid.unique())].sort_values(["icustayid", "bloc"]); f = R.groupby("icustayid").first()
age = (f.age / 365.25 if f.age.median() > 200 else f.age).reindex(P.index)        # as in cohorts/table1.py
sex = f.gender.reindex(P.index); sofa_last = S.groupby("icustayid").SOFA.last().reindex(P.index)
M = {"CTA-DBN": "CTA-DBN", "LR": "LR", "GBDT": "GBDT"}
grp = {"All": np.ones(len(P), bool), "Female": (sex == 1).to_numpy(), "Male": (sex == 0).to_numpy(), "Age < 65": (age < 65).to_numpy(),
       "Age ≥ 65": (age >= 65).to_numpy(), "Last-window SOFA < 6": (sofa_last <= 2).to_numpy(), "Last-window SOFA ≥ 6": (sofa_last >= 3).to_numpy()}

def stats(y, p):
    c = calibration_intercept_slope(y, p)
    return roc_auc_score(y, p), c["O_over_E"], c["cal_slope"]

rng = np.random.default_rng(SEED); out, diff = [], []
for gname, m in grp.items():
    y = P.y.to_numpy()[m]; preds = {k: P[c].to_numpy()[m] for k, c in M.items()}; n = len(y)
    point = {k: stats(y, p) for k, p in preds.items()}
    boot = {k: [] for k in M}
    for _ in range(B):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():
            continue
        for k, p in preds.items():
            boot[k].append(stats(y[i], p[i]))
    for k in M:
        a = np.array(boot[k]); lo, hi = np.percentile(a, [2.5, 97.5], axis=0)
        out.append(dict(subgroup=gname, model=k, n=n, deaths=int(y.sum()), reps=len(a),
                        AUROC=point[k][0], AUROC_lo=lo[0], AUROC_hi=hi[0], O_over_E=point[k][1], OE_lo=lo[1], OE_hi=hi[1],
                        cal_slope=point[k][2], slope_lo=lo[2], slope_hi=hi[2]))
    for comp in ("LR", "GBDT"):
        d = np.array(boot["CTA-DBN"])[:, 0] - np.array(boot[comp])[:, 0]
        diff.append(dict(subgroup=gname, comparison=f"CTA-DBN minus {comp}", dAUROC=point["CTA-DBN"][0] - point[comp][0],
                         lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5)))
O = pd.DataFrame(out); D = pd.DataFrame(diff)
O.to_csv(RESULTS / "subgroup_ci.csv", index=False); D.to_csv(RESULTS / "subgroup_auroc_diff.csv", index=False)
pd.set_option("display.width", 250)
print(O.round(3).to_string(index=False)); print(D.round(3).to_string(index=False))
