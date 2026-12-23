"""Table 3: next-window prediction on the external cohort.

For each state variable the model's predicted next-window distribution is compared with the empirical one, conditioned
on the REVEAL parent sets of the conference model, over configurations with at least 50 transitions. Reports the
Kullback-Leibler and Jensen-Shannon divergences in nats, as a support-weighted mean and a median over configurations,
for the final model and for a transition-count table.

  python -m evaluation.next_window
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pickle

import numpy as np
import pandas as pd

from ctadbn import data, dbn, evaluation as ev, search
from ctadbn.data import EPS
from ctadbn.paths import RESULTS

D = data.load("carevue"); V = D["V"]; r = data.next_rows(D); pa = dbn.embc_parents()
def pred_of(tag, K, s):
    spec = search.load_spec(tag)[0]; S = pickle.load(open(search.mfile(tag, K, s), "rb")); return ev.dbn_predictors(spec, S["P"], K, D)[0]
LLs = lambda tag, K: [pickle.load(open(search.mfile(tag, K, s), "rb"))["LL"][-1] for s in range(5) if search.mfile(tag, K, s).exists()]
s_cta = int(np.argmax(LLs("final", 8)))
P = {"CTA-DBN": pred_of("final", 8, s_cta), "Counts": ev.counting_predictors(D)[0]}
FULL = {"AL": "Arterial lactate (AL)", "MAP": "Mean arterial pressure (MAP)", "PF": "PaO2/FiO2 ratio (PF)", "SC": "Serum creatinine (SC)", "PC": "Platelet count (PC)",
        "GCS": "Glasgow Coma Scale (GCS)", "TB": "Total bilirubin (TB)", "CFB": "Cumulative fluid balance (CFB)", "SOFA": "SOFA score (SOFA)"}
rows = []
for j, c in enumerate(data.SC):
    nm = data.NAMES9[j]; par = [p for p, _ in pa[c]]; nc = 5 ** len(par)
    key = np.ravel_multi_index([V[r - 1, p] for p in par], [5] * len(par)); x = V[r, c]; sup = np.bincount(key, minlength=nc)
    emp = np.zeros((nc, 5)); np.add.at(emp, (key, x), 1); keep = np.where(sup >= 50)[0]; w = sup[keep] / sup[keep].sum()
    row = {"Variable": FULL[nm], "REVEAL parents": ", ".join(data.NAMES9[data.SC.index(p)] if p in data.SC else {8: "IV", 9: "VP"}[p] for p in par),
           "Possible configurations": nc, "Supported configurations": len(keep)}
    for m, pr in P.items():
        mod = np.zeros((nc, 5)); np.add.at(mod, key, pr[r, j]); KL, JS = [], []
        for k in keep:
            p_ = emp[k] / sup[k] + EPS; p_ /= p_.sum(); q = mod[k] / sup[k] + EPS; q /= q.sum(); m_ = (p_ + q) / 2
            KL.append(np.sum(p_ * np.log(p_ / q))); JS.append(0.5 * np.sum(p_ * np.log(p_ / m_)) + 0.5 * np.sum(q * np.log(q / m_)))
        row.update({f"{m} KL wmean": float(np.sum(w * KL)), f"{m} KL median": float(np.median(KL)), f"{m} JS wmean": float(np.sum(w * JS)), f"{m} JS median": float(np.median(JS))})
    rows.append(row)
T3 = pd.DataFrame(rows); T3.to_csv(RESULTS / "table3_nextwindow.csv", index=False)
pd.set_option("display.width", 250); print("EM start", s_cta, "transitions", len(r))
print(T3[["Variable", "REVEAL parents", "Possible configurations", "Supported configurations", "CTA-DBN KL wmean", "CTA-DBN KL median", "CTA-DBN JS wmean", "CTA-DBN JS median", "Counts JS wmean"]].round(4).to_string(index=False))
