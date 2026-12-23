"""Treatment response in hypotensive windows (Fig. 3a-b).

For each dose level of each treatment, the model's contrast in P(next-window MAP >= 65 mmHg) against giving nothing,
averaged over the hypotensive windows of each SOFA group, with the range over the five EM starts. The numbers come
from the evaluation files written by learning.stage3_memory; the logistic benchmark on the same windows is printed
beside them.

  python -m evaluation.treatment_response
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os

import pandas as pd

from ctadbn import data
from ctadbn.paths import RESULTS

TAG = os.environ.get("CTADBN_TAG", "final")
K = 8
DOSE = {"IV": ["< 500 mL", "500-1000 mL", "1-2 L", ">= 2 L"], "VP": ["< 0.08", "0.08-0.20", "0.20-0.45", ">= 0.45"]}
GROUPS = [g for g, _ in data.GROUPS]

E = {s: pd.read_csv(RESULTS / f"eval_dbn_{TAG}_K{K}_s{s}.csv").iloc[0] for s in range(5)
     if (RESULTS / f"eval_dbn_{TAG}_K{K}_s{s}.csv").exists()}
chosen = max(E, key=lambda s: E[s].LL_joint)       # the start reported in the article
rows = []
for t in ("IV", "VP"):
    for level in list(range(1, 5)) + ["any (mean of levels 1-4)"]:
        key = f"{t}{level if level != 'any (mean of levels 1-4)' else ''}"
        for g in GROUPS:
            v = [e[f"{key} {g}"] for e in E.values()]
            row = dict(treatment=t, level=level, dose=DOSE[t][level - 1] if isinstance(level, int) else "",
                       group=g, final_DBN=float(E[chosen][f"{key} {g}"]), final_min=float(min(v)), final_max=float(max(v)))
            if not isinstance(level, int):
                row["final_lo"], row["final_hi"] = float(E[chosen][f"{key} {g} lo"]), float(E[chosen][f"{key} {g} hi"])
            rows.append(row)
W = pd.DataFrame(rows)
W.to_csv(RESULTS / "treatment_response.csv", index=False)
pd.set_option("display.width", 220)
print("EM start", chosen, "of", len(E))
print(W.round(3).to_string(index=False))
bench = RESULTS / "benchmark_hypotensive_LR.csv"
if bench.exists():
    print(pd.read_csv(bench).round(3).to_string(index=False))
