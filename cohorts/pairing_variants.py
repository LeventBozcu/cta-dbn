"""Modelling files for the treatment-pairing sensitivity analysis (Section 2.4, Fig. S3).

    nextwindow  each window's state paired with the next window's treatment, the decision-aligned convention
    samewindow  the same rows with the original pairing, so that both are scored on identical transitions

Each stay's last window has no next treatment and is dropped from both.

Input:  cache/modelling_mimic_iv.csv, cache/modelling_carevue.csv
Output: cache/modelling_*_nextwindow.csv, cache/modelling_*_samewindow.csv

  python -m cohorts.pairing_variants
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pathlib import Path
import pandas as pd
from ctadbn.paths import CACHE as C
for f in ("mimic_iv", "carevue"):
    S = pd.read_csv(C / f"modelling_{f}.csv").sort_values(["icustayid", "bloc"], kind="mergesort").reset_index(drop=True)
    ok = (S.icustayid.shift(-1) == S.icustayid) & (S.bloc.shift(-1) - S.bloc == 1)
    T = S[ok].copy(); T.to_csv(C / f"modelling_{f}_samewindow.csv", index=False)
    N = S.copy(); N["action"] = S.action.shift(-1); N = N[ok].copy(); N["action"] = N.action.astype(int); N.to_csv(C / f"modelling_{f}_nextwindow.csv", index=False)
    print(f, "rows", len(S), "->", len(N), "| IV level differs from same-window", round(float((N.action // 5 != T.action // 5).mean()), 3),
          "| VP level differs", round(float((N.action % 5 != T.action % 5).mean()), 3))
