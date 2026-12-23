"""Tables S5 and S6: the ablations and the initialization checks.

Collects three aggregate tables from the evaluation files already written: links against memory at the same EM start,
the sensitivity of each stage to its initialization, and how stable the learned links are over three link searches.

  python -m evaluation.ablations
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from ctadbn.paths import RESULTS

ev = lambda t, s: pd.read_csv(RESULTS / f"eval_dbn_{t}_K8_s{s}.csv").iloc[0]
def rec(t):
    d = pd.read_csv(RESULTS / f"sim_check_{t}_s0.csv"); d = d[d.cohort == "hypotensive pool"].set_index("hours")
    return {f"recovery_gap_{h}h": d.loc[h, "pred"] - d.loc[h, "obs"] for h in (4, 12, 24)}
# 1) links and memory, all at EM start 0 of Stage 2/3
A = []
for t, l, m in (("coreonly", "no", "no"), ("stage2", "yes", "no"), ("memoryonly", "no", "yes"), ("final", "yes", "yes")):
    d = ev(t, 0); A.append(dict(model=t, links=l, memory=m, n_params=d.n_params, joint_logloss=d.LL_joint, sum9_logloss=d.LL_sum9,
                                JS_mean=d.JS_mean, pool_AUROC=d.pool_AUROC, **rec(t)))
pd.DataFrame(A).to_csv(RESULTS / "ablation_2x2.csv", index=False)
# 2) initialization
I = []
for t in ("stage1", "stage2", "final"):
    for s in range(5):
        d = ev(t, s); I.append(dict(check="parameter start (structure fixed)", model=t, start=s, n_params=d.n_params, BIC=d.BIC_state, joint_logloss=d.LL_joint, pool_AUROC=d.pool_AUROC))
for t, lab in (("stage1", "Stage 1 from the conference (REVEAL) structure"), ("stage1empty", "Stage 1 from empty structure (own lag only)")):
    d = ev(t, 0); I.append(dict(check=lab, model=t, start=0, n_params=d.n_params, BIC=d.BIC_state, joint_logloss=d.LL_joint, pool_AUROC=d.pool_AUROC,
                                **{f"{a} effect SOFA {g}": d[f"{a} SOFA {g}"] for a in ("IV", "VP") for g in ("0-2", "3", "4")}))
for t, s in (("stage2", 0), ("stage2start1", 1), ("stage2start2", 2)):
    d = ev(t, s); I.append(dict(check="Stage 2 link search re-run from EM start", model=t, start=s, n_params=d.n_params, BIC=d.BIC_state, joint_logloss=d.LL_joint,
                                pool_AUROC=d.pool_AUROC, n_links=len(d.arcs.split("; "))))
pd.DataFrame(I).to_csv(RESULTS / "ablation_init_sensitivity.csv", index=False)
# 3) link stability over the three link searches
L = {t: set(ev(t, s).arcs.split("; ")) for t, s in (("stage2", 0), ("stage2start1", 1), ("stage2start2", 2))}
allk = sorted(set().union(*L.values()), key=lambda a: (a.split("->")[1], a.split("->")[0]))
S = pd.DataFrame([dict(link=a, final=a in L["stage2"], start1=a in L["stage2start1"], start2=a in L["stage2start2"]) for a in allk]); S["found_in"] = S[["final", "start1", "start2"]].sum(1)
S.to_csv(RESULTS / "ablation_link_stability.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(pd.DataFrame(A).round(4).to_string()); print(pd.DataFrame(I).round(4).to_string()); print(S.to_string()); print(S.found_in.value_counts())
