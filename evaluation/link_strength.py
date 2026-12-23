"""Table S4: how much each learned link is worth.

Drops one link at a time from the final model and refits that family, giving the change in expected log-likelihood on
the development cohort (nats per 1,000 transitions) and the matching change in BIC, together with the largest absolute
log-odds contrast of the link's additive term. The run is resumable: each call works for about 100 seconds and saves
its progress, so repeat it until it prints the table. Also writes the comparison of the structures of Table S2.

  python -m evaluation.link_strength      (set TAG to score another structure; default: the final model)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import os
import pickle
import time

import numpy as np
import pandas as pd

from ctadbn import additive as ad, data, dbn
from ctadbn.paths import CACHE, RESULTS

TAG = os.environ.get("TAG", "final"); spec, pn, add, tr = ad.load_spec(TAG); S = pickle.load(open(ad.mfile(TAG, 0), "rb")); D = data.load("mimic_iv"); V = D["V"]; nr = data.next_rows(D); n = len(nr)
PROG = CACHE / f"link_strength_prog_{TAG}{data.SUFFIX}.json"; done = json.load(open(PROG)) if PROG.exists() else {}
t0 = time.time()
gf = CACHE / f"link_strength_gamma_{TAG}{data.SUFFIX}.npy"
if not gf.exists(): _, o = dbn.estep(spec, S["P"], D, ad.K, keep_post=True); np.save(gf, o["gamma"].astype(np.float32))
g = np.load(gf).astype(float); rows = [r for v in done.values() for r in v]
for c in ad.SC:
    if str(c) in done: continue
    obs = sorted(ad.CORE[c] + [(z, 1) for z in add[c]]); N = ad.fam_counts(V, nr, c, obs, g); ax = ad.add_axes_of(c, add, obs)
    ff = CACHE / f"link_strength_full_{TAG}_{c}{data.SUFFIX}.npz"
    if ff.exists(): Z = np.load(ff); w, llf = Z["w"], float(Z["llf"])
    else:
        if time.time() - t0 > 40: break
        _, w, llf = ad.loglin(N, ax, maxiter=600, gtol=1e-4); np.savez(ff, w=w, llf=llf); print(ad.NM[c], "full fit", round(time.time() - t0), "s", flush=True)
    th_size = int(np.prod([1 if i in ax else s for i, s in enumerate(N.shape)])); phis = np.split(w[th_size:], np.cumsum([dbn.SIZE[obs[a_][0]] * 5 for a_ in ax])[:-1])
    part = done.get(f"{c}_part", {})
    for a, ph in zip(ax, phis):
        z = obs[a][0]
        if str(z) in part: continue
        if time.time() - t0 > 100: break
        Nm = N.sum(axis=a); axm = [b - (b > a) for b in ax if b != a]
        w0 = np.concatenate([w[:th_size]] + [q for a2, q in zip(ax, phis) if a2 != a])   # warm start: full fit without this term
        _, _, llm = ad.loglin(Nm, axm, w0=w0, maxiter=600, gtol=1e-4)
        P_ = ph.reshape(dbn.SIZE[z], 5); P_ = P_ - P_[:, :1]; P_ = P_ - P_[:1, :]
        part[str(z)] = dict(child=ad.NM[c], parent=ad.NM[z], kind="own history" if z >= 13 else "between variables", d_ll_per_1000=(llf - llm) / n * 1000, d_ll=llf - llm,
                            d_BIC=(llf - llm) - 0.5 * 4 * (dbn.SIZE[z] - 1) * np.log(n), max_abs_logodds=float(np.abs(P_).max()))
        done[f"{c}_part"] = part; json.dump(done, open(PROG, "w")); print(ad.NM[c], "<-", ad.NM[z], round(time.time() - t0), "s", flush=True)
    if len(part) == len(ax):
        done[str(c)] = list(part.values()); done.pop(f"{c}_part"); json.dump(done, open(PROG, "w"))
    else: break
rows = [r for k, v in done.items() if not k.endswith("_part") for r in v]
if sum(1 for k in done if not k.endswith('_part')) < len(ad.SC): sys.exit(0)
R = pd.DataFrame(rows).sort_values("d_ll", ascending=False); R.to_csv(RESULTS / f"link_strength{data.SUFFIX}.csv", index=False)
pd.set_option("display.width", 200); print(R.round(2).to_string(index=False))
E = {t: pd.read_csv(RESULTS / f"eval_dbn_{t}_K8_s0{data.SUFFIX}.csv").iloc[0] for t in ("stage1", "stage1heldout", "stage2max3", "stage2", "final")}
lab = {"stage1": "BIC, tabular CPTs", "stage1heldout": "held-out log-likelihood, tabular CPTs", "stage2max3": "BIC, additive arcs, at most 3 per variable", "stage2": "BIC, additive arcs, at most 4 per variable", "final": "BIC, additive arcs (at most 4) + own history (final)"}
narcs = {"stage1": 1, "stage1heldout": 12, "stage2max3": 24, "stage2": 30, "final": sum(1 for v in add.values() for z in v if z < 13)}   # inter-state + treatment arcs beyond own lag (r2: IV->MAP, IV->CFB, GCS->PF)
T = pd.DataFrame([dict(model=lab[t], inter_state_arcs=narcs[t], n_params=int(E[t].n_params), train_BIC=E[t].BIC_state, LL_joint=E[t].LL_joint,
                       LL_sum9=E[t].LL_sum9, JS_mean=E[t].JS_mean, pool_AUROC=E[t].pool_AUROC, pool_Brier=E[t].pool_brier) for t in ("stage1", "stage1heldout", "stage2max3", "stage2", "final")])
T.to_csv(RESULTS / f"structure_comparison{data.SUFFIX}.csv", index=False); print(T.round(4).to_string(index=False))
