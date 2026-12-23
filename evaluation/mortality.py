"""Table 4: in-hospital mortality on the external cohort.

Scores the mortality node of Eq. (3) against logistic regression, a gradient-boosted decision tree, SAPS-II and OASIS.
The two severity scores are mapped to probabilities with their published logistic equations. Intervals and p values come
from a paired bootstrap over stays (1,000 resamples) against the model, and the calibration slope from a logistic
recalibration of the predicted log-odds.

  python -m evaluation.mortality          (after evaluation.mortality_baselines and learning.mortality_node)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from ctadbn.data import COHORT
from ctadbn.evaluation import bootstrap, calibration_intercept_slope
from ctadbn.mortality import SEVERITY
from ctadbn.paths import RESULTS

Pr = pd.read_csv(RESULTS / "mortality_predictions_carevue.csv")
S = pd.read_csv(COHORT["carevue"].parent / SEVERITY["carevue"]).set_index("icustay_id").loc[Pr.icustayid]
y = Pr.y.to_numpy(int); s, o = S.sapsii.to_numpy(float), S.oasis.to_numpy(float)
M = {"CTA-DBN": Pr["CTA-DBN"].to_numpy(),
     "LR": Pr["LR"].to_numpy(), "GBDT": Pr["GBDT"].to_numpy(),
     "SAPS-II": 1 / (1 + np.exp(-(-7.7631 + 0.0737 * s + 0.9971 * np.log(s + 1)))), "OASIS": 1 / (1 + np.exp(-(-6.1746 + 0.1275 * o)))}
B = bootstrap(y, M, ref="CTA-DBN"); B.to_csv(RESULTS / "table4_mortality_bootstrap.csv", index=False)
cal = {k: calibration_intercept_slope(y, v) for k, v in M.items()}
T4 = []
for k in M:
    g = B[B.method == k].set_index("metric"); row = {"Method": k, "n stays": len(y), "deaths": int(y.sum())}
    for m in ("AUROC", "PRAUC", "Brier", "ECE"):
        row[m] = g.loc[m, "value"]; row[f"{m} lo"] = g.loc[m, "ci_lo"]; row[f"{m} hi"] = g.loc[m, "ci_hi"]; row[f"p {m}"] = g.loc[m, "p_vs_ref"] if "p_vs_ref" in g else np.nan
    c_ = cal[k]; row["cal intercept"], row["cal slope"] = (c_["cal_in_the_large"], c_["cal_slope"]) if isinstance(c_, dict) else (c_[0], c_[1]); row["O/E"] = y.mean() / M[k].mean(); T4.append(row)
T4 = pd.DataFrame(T4); T4.to_csv(RESULTS / "table4_mortality.csv", index=False); print(T4.round(4).T.to_string())
