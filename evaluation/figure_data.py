"""Every number the figures draw, written to figures/data/.

The figure scripts read these files only, so Figs. 1-3 and S2-S5 can be redrawn with numpy, pandas and matplotlib and
no patient data. The curve points of Fig. S2 are computed here from the per-stay predictions and stay on this computer
with them.

  python -m evaluation.figure_data
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import glob
import json
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from ctadbn import fitted as fm
from ctadbn.data import COHORT
from ctadbn.mortality import SEVERITY
from ctadbn.paths import CACHE, FIGURES, MODEL, RESULTS

DD = FIGURES / "data"
DD.mkdir(parents=True, exist_ok=True)

NAME = {0: "AL", 1: "MAP", 2: "PF", 3: "SC", 4: "PC", 5: "GCS", 6: "TB", 7: "CFB", 8: "IV", 9: "VP", 10: "SOFA", 12: "B"}
NAME.update({13 + j: n + "(t-1)" for j, n in enumerate(["AL", "MAP", "PF", "SC", "PC", "GCS", "TB", "CFB", "SOFA"])}); NAME.update({22: "IV(t-1)", 23: "VP(t-1)"})
# ---- fig1: structure from the packaged model
M = fm.load(); fams = []
for f in M["spec"]:
    if f["child"] == 12: continue
    fams.append({"child": "H" if f["child"] == "H" else NAME[f["child"]], "slice": f["rows"], "parents": [[NAME[p], int(l)] for p, l in f["obs"]],
                 "latent_parent": bool(f["latent"]) if f["latent"] is not None else True})
SJ = json.loads(str(np.load(MODEL / "cta_dbn_final.npz", allow_pickle=True)["spec_json"]))
ADD = {NAME[int(c)]: [NAME[z] for z in v] for c, v in SJ.get("additive", {}).items()}
AS = pd.read_csv(RESULTS / "link_strength.csv") if ADD else None
json.dump({"families": fams, "mortality_inputs": [str(x) for x in M["node"]["feats"]] + ["H_T", "B"], "K": M["K"], "additive": ADD,
           "arc_strength": [] if AS is None else [dict(child=r.child, parent=r.parent, gain_per_1000=round(float(r.d_ll_per_1000), 4)) for r in AS.itertuples()]},
          open(DD / "structure.json", "w"), indent=1)
# ---- fig2: per-start CareVue evaluation (one-step log-loss and Table-4 JS)
V9 = ["AL", "MAP", "PF", "SC", "PC", "GCS", "TB", "CFB", "SOFA"]; rows = []
def best_start(tag, K, n): return int(np.argmax([pickle.load(open(CACHE / f"fit_{tag}_K{K}_s{s}.pkl", "rb"))["LL"][-1] for s in range(n)]))
for model, pat, tag, K in (("counts", "eval_counting.csv", None, None), ("cta", "eval_dbn_final_K8_s*.csv", "final", 8)):
    fs = sorted(glob.glob(str(RESULTS / pat))); b = best_start(tag, K, len(fs)) if tag else 0
    for s, f in enumerate(fs):
        E = pd.read_csv(f).iloc[0]
        for v in V9: rows.append(dict(model=model, start=s, best=s == b, variable=v, logloss=E[f"LL_{v}"], js=E[f"JS_{v}"]))
        rows.append(dict(model=model, start=s, best=s == b, variable="Sum of marginals", logloss=E["LL_sum9"], js=np.nan))
        rows.append(dict(model=model, start=s, best=s == b, variable="Joint", logloss=E["LL_joint"], js=np.nan))
pd.DataFrame(rows).to_csv(DD / "transition_by_start.csv", index=False)
# ---- fig3: mortality curves, calibration deciles, summary (AUROC / PR-AUC from Table 5)
P = pd.read_csv(RESULTS / "mortality_predictions_carevue.csv")
S = pd.read_csv(COHORT["carevue"].parent / SEVERITY["carevue"]).set_index("icustay_id").loc[P.icustayid]
y = P.y.to_numpy(int); s_, o_ = S.sapsii.to_numpy(float), S.oasis.to_numpy(float)
MOD = {"cta": P["CTA-DBN"].to_numpy(),
       "lr": P["LR"].to_numpy(), "gbdt": P["GBDT"].to_numpy(),
       "sapsii": 1 / (1 + np.exp(-(-7.7631 + 0.0737 * s_ + 0.9971 * np.log(s_ + 1)))), "oasis": 1 / (1 + np.exp(-(-6.1746 + 0.1275 * o_)))}
T4 = pd.read_csv(RESULTS / "table4_mortality.csv").set_index("Method")
key = {"cta": "CTA-DBN", "lr": "LR", "gbdt": "GBDT", "sapsii": "SAPS-II", "oasis": "OASIS"}
roc, pr, cal, summ = [], [], [], []
for m, p in MOD.items():
    f, t, _ = roc_curve(y, p); roc.append(pd.DataFrame(dict(model=m, fpr=f, tpr=t)))
    pp, rr, _ = precision_recall_curve(y, p); pr.append(pd.DataFrame(dict(model=m, recall=rr, precision=pp)))
    q = np.quantile(p, np.linspace(0, 1, 11)); k = np.clip(np.searchsorted(q[1:-1], p, side="right"), 0, 9)
    cal.append(pd.DataFrame(dict(model=m, decile=np.arange(1, 11), mean_predicted=[p[k == j].mean() for j in range(10)], observed=[y[k == j].mean() for j in range(10)], n=[int((k == j).sum()) for j in range(10)])))
    summ.append(dict(model=m, auroc=T4.loc[key[m], "AUROC"], prauc=T4.loc[key[m], "PRAUC"], prevalence=y.mean(), n=len(y)))
pd.concat(roc).to_csv(DD / "mortality_roc.csv", index=False); pd.concat(pr).to_csv(DD / "mortality_pr.csv", index=False)
pd.concat(cal).to_csv(DD / "mortality_calibration.csv", index=False); pd.DataFrame(summ).to_csv(DD / "mortality_summary.csv", index=False)
# ---- fig4: dose-response what-ifs, both pairings
Wp = pd.read_csv(RESULTS / "treatment_response.csv"); Wp = Wp[Wp.level.astype(str).str.isdigit()]
Wn = pd.read_csv(RESULTS / "pairing_sensitivity.csv"); Wn = Wn[Wn.pairing.str.startswith("next") & Wn.level.astype(str).str.isdigit()]
pd.concat([pd.DataFrame(dict(pairing="same", treatment=Wp.treatment, level=Wp.level.astype(int), group=Wp.group, value=Wp.final_DBN, lo=Wp.final_min, hi=Wp.final_max)),
           pd.DataFrame(dict(pairing="next", treatment=Wn.treatment, level=Wn.level.astype(int), group=Wn.group, value=Wn.value, lo=Wn.start_min, hi=Wn.start_max))]).to_csv(DD / "treatment_response.csv", index=False)
# ---- figS1: treatment-level shares
L = pd.read_csv(RESULTS / "treatment_levels.csv"); L = L[L.coding.str.contains("clinical")]; rows = []
for _, r in L.iterrows():
    for sub, pre in (("all", "level"), ("hypotensive", "hypotensive level")):
        for i in range(5): rows.append(dict(cohort=r.cohort, treatment=r.coding.split()[0], subset=sub, level=i, percent=100 * r[f"{pre} {i}"]))
pd.DataFrame(rows).to_csv(DD / "treatment_levels.csv", index=False)
print("written:", sorted(os.listdir(DD)))
