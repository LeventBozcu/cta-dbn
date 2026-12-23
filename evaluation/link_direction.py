"""Table S4: which way each learned link runs.

Partial dependence on the development cohort: for each link the parent is set to every level in turn, the other parents
are left as observed and the latent state comes from the E-step posterior, and the mean level of the child in the next
window is averaged over transitions. Levels are ordered by value, so a positive slope means a higher parent level goes
with a higher child level.

  python -m evaluation.link_direction
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pickle

import numpy as np
import pandas as pd

from ctadbn import additive as ad, data, dbn
from ctadbn.paths import RESULTS

spec, pn, add, tr = ad.load_spec("final"); S = pickle.load(open(ad.mfile("final", 0), "rb")); D = data.load("mimic_iv"); V = D["V"]; nr = data.next_rows(D)
_, o = dbn.estep(spec, S["P"], D, ad.K, keep_post=True); g = o["gamma"]
rng = np.random.default_rng(0); rows = np.sort(rng.choice(nr, 150000, replace=False)); lev = np.arange(5); out = []
for c in ad.SC:
    f = [f for f in spec if f["name"] == f"x{c}_next"][0]; P = S["P"][f["share"]]; obs = f["obs"]
    cfg = [V[rows - 1, p] for p, _ in obs]; G = g[rows]
    for a, (z, _) in enumerate(obs):
        if z not in add[c] or z >= 13: continue   # between-variable arcs only
        pdv = []
        for l in range(5):
            idx = list(cfg); idx[a] = np.full(len(rows), l)
            Px = P[tuple(idx)]                       # rows x K x 5
            pdv.append(float(np.mean(np.einsum("rk,rkx,x->r", G, Px, lev))))
        sup = np.bincount(V[rows - 1, z], minlength=5) / len(rows)
        w = sup; zbar = (w * lev).sum(); slope = float((w * (lev - zbar) * (np.array(pdv) - (w * np.array(pdv)).sum())).sum() / (w * (lev - zbar) ** 2).sum())
        out.append(dict(child=ad.NM[c], parent=ad.NM[z], **{f"E_child_at_parent_level{l}": round(pdv[l], 3) for l in range(5)},
                        **{f"share_parent_level{l}": round(sup[l], 3) for l in range(5)}, weighted_slope=round(slope, 4)))
R = pd.DataFrame(out); R.to_csv(RESULTS / f"link_direction{data.SUFFIX}.csv", index=False); pd.set_option("display.width", 250)
print(R[["parent", "child"] + [f"E_child_at_parent_level{l}" for l in range(5)] + ["weighted_slope"] + [f"share_parent_level{l}" for l in range(5)]].to_string(index=False))
