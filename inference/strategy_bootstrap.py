"""Confidence intervals for the treatment strategies of Fig. 3c.

Resamples stays 1,000 times with a fixed seed and repeats the simulation, so the intervals reflect patient sampling;
uncertainty about the model itself is reported separately as the range over EM starts.

  python -m inference.strategy_bootstrap
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os
import time

import numpy as np
import pandas as pd

from inference import simulate as sim

B, SEED, S = 1000, 2026, 200
CONTRASTS = [("fluid", "none"), ("vasopressor", "none"), ("both", "none"),
             ("fluid", "vasopressor"), ("both", "fluid"), ("both", "vasopressor")]

Z = sim.load_prep(); V, alpha = Z["V"], Z["alpha"]; rows = sim.pool_rows(Z); n = len(rows)
sofa, al, cfb = V[rows, 10], V[rows, 0], V[rows, 7]
groups = {"All hypotensive windows": np.ones(n, bool), "SOFA < 6": sofa <= 2, "SOFA 6-9": sofa == 3, "SOFA >= 10": sofa == 4,
          "Early sepsis (SOFA < 6, lactate < 2)": (sofa <= 2) & (al <= 1), "High lactate (>= 4 mmol/L)": al >= 3,
          "Fluid overload (balance >= 3 L)": cfb == 4}
stay = Z["stay"][rows]; ust, sidx = np.unique(stay, return_inverse=True); ns = len(ust)
print("pool windows", n, "stays", ns, flush=True)

p65 = {}
for mode in ("policy", "fixed"):
    for arm, tr in sim.STRATS.items():
        t0 = time.time()
        R = sim.run(V[rows], alpha[rows], S, 11, (np.full(n, tr[0]), np.full(n, tr[1])), mode)
        p65[mode, arm] = R["dist"][:, :, 1, 2:].sum(-1).astype(np.float64)      # (n, 6)
        print(mode, arm, f"{time.time() - t0:.0f}s", flush=True)

W = np.random.default_rng(SEED).multinomial(ns, np.full(ns, 1.0 / ns), size=B).astype(np.float64)   # (B, stays) draw counts
out = []
for mode in ("policy", "fixed"):
    for a, b in CONTRASTS:
        d = p65[mode, a] - p65[mode, b]                                         # (n, 6) per-window contrast
        for g, m in groups.items():
            gs = sidx[m]; cnt = np.bincount(gs, minlength=ns).astype(np.float64)
            sums = np.stack([np.bincount(gs, weights=d[m, k], minlength=ns) for k in range(sim.HOR)], 1)   # (stays, 6)
            est = sums.sum(0) / cnt.sum(); bs = (W @ sums) / (W @ cnt)[:, None]
            lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
            for k in range(sim.HOR):
                out.append(dict(mode=mode, contrast=f"{a} - {b}", group=g, hours=4 * (k + 1), n_windows=int(m.sum()),
                                n_stays=int((cnt > 0).sum()), estimate=est[k], ci_low=lo[k], ci_high=hi[k]))
res = pd.DataFrame(out)
res.to_csv(os.path.join(sim.OUT, "strategy_bootstrap.csv"), index=False)

# check: the point estimates against the simulation run with the same seed
chk = []
for mode in ("policy", "fixed"):
    old = pd.read_csv(os.path.join(sim.OUT, f"sim_strategies_{mode}.csv"))
    for arm in ("fluid", "vasopressor", "both"):
        for g in groups:
            for h in (4, 12, 24):
                o = old[(old.arm == arm) & (old.group == g) & (old.hours == h)].p_map65.values - old[(old.arm == "none") & (old.group == g) & (old.hours == h)].p_map65.values
                if len(o): chk.append(abs(o[0] - res[(res["mode"] == mode) & (res.contrast == f"{arm} - none") & (res.group == g) & (res.hours == h)].estimate.values[0]))
print("max |estimate - c1 run|:", max(chk) if chk else "no c1 file")
pd.set_option("display.width", 220)
show = res[(res.group == "All hypotensive windows") & res.hours.isin([4, 12, 24])]
print(show[["mode", "contrast", "hours", "estimate", "ci_low", "ci_high"]].round(3).to_string(index=False))
