"""Fig. S3: pairing each state with the same window's treatment or the next window's.

Refits the final structure under both pairings and scores them on identical external transitions (each stay's last
window removed in both), for every EM start.

  python -m evaluation.pairing_sensitivity
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os
import pickle

import numpy as np
import pandas as pd

from ctadbn.paths import CACHE, RESULTS

G = ("SOFA 0-2", "SOFA 3", "SOFA 4"); rows = []
for d, lab in (("samewindow", "same window (primary)"), ("nextwindow", "next window (decision-aligned)")):
    FT = os.environ.get("CTADBN_TAG", "final"); ss = [s for s in range(5) if (RESULTS / f"eval_dbn_{FT}_K8_s{s}_{d}.csv").exists()]
    E = {s: pd.read_csv(RESULTS / f"eval_dbn_{FT}_K8_s{s}_{d}.csv").iloc[0] for s in ss}
    LL = {s: pickle.load(open(CACHE / f"fit_{FT}_K8_s{s}_{d}.pkl", "rb"))["LL"][-1] for s in ss}; b = max(LL, key=LL.get)
    base = dict(pairing=lab, chosen_start=b, LL_joint=E[b].LL_joint, LL_joint_mean=np.mean([e.LL_joint for e in E.values()]), JS_mean=E[b].JS_mean, pool_AUROC=E[b].pool_AUROC)
    for t in ("IV", "VP"):
        for lv in ("", "1", "2", "3", "4"):
            for g in G:
                k = f"{t}{lv} {g}"; v = [e[k] for e in E.values()]
                rows.append(dict(base, treatment=t, level=lv or "any", group=g, value=E[b][k], start_min=min(v), start_max=max(v),
                                 ci_lo=E[b].get(f"{k} lo", np.nan) if lv == "" else np.nan, ci_hi=E[b].get(f"{k} hi", np.nan) if lv == "" else np.nan))
R = pd.DataFrame(rows); R.to_csv(RESULTS / "pairing_sensitivity.csv", index=False)
pd.set_option("display.width", 250)
print(R.drop_duplicates("pairing")[["pairing", "chosen_start", "LL_joint", "LL_joint_mean", "JS_mean", "pool_AUROC"]].round(4).to_string(index=False))
P = R.pivot_table(index=["treatment", "level", "group"], columns="pairing", values="value").round(3)
Q = R.assign(rng=R.start_min.round(3).astype(str) + "–" + R.start_max.round(3).astype(str)).pivot_table(index=["treatment", "level", "group"], columns="pairing", values="rng", aggfunc="first")
print(P.join(Q, rsuffix=" range").to_string())
