"""Fit the mortality node on top of the fitted transition model (Section 2.2, Eq. 3).

The transition model is held fixed. For every stay the forward filter gives P(H_T | x_1:T) over the last contiguous
segment, and the node is fitted by EM over the latent state with ridge-penalised Newton M-steps.

  python -m learning.mortality_node select    80/20 split of the development cohort, validation log-loss per variant
  python -m learning.mortality_node test      refit on all of it, score once on the external cohort

The chosen variant is the first one below, the one reported in the article. CTADBN_SEED picks the EM start of the
transition model; without it the start with the highest training log-likelihood is used.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from ctadbn.data import COHORT, MODELLING
from ctadbn.evaluation import bootstrap, calibration_intercept_slope, metrics
from ctadbn.mortality import INPUTS, SEVERITY, cohort, design, final_dbn, fit_node, predict_node, terminal_posterior
from ctadbn.paths import RESULTS

VARIANTS = {"CTA-DBN": INPUTS, "CTA-DBN, baseline covariates only": []}
REF = "CTA-DBN"


def score(y, p):
    return dict(logloss=log_loss(y, np.clip(p, 1e-12, 1 - 1e-12)), AUROC=roc_auc_score(y, p), Brier=brier_score_loss(y, p))


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "test"
    seed = int(os.environ["CTADBN_SEED"]) if os.environ.get("CTADBN_SEED") else None
    spec, P, f, ll = final_dbn(seed=seed)
    print("transition model:", Path(f).name, "training log-likelihood", round(ll, 1), flush=True)
    ids, ev, y = cohort("mimic_iv")
    q = terminal_posterior(spec, P, MODELLING["mimic_iv"]).loc[ids].to_numpy()
    if stage == "select":
        tr, va = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=1)
        rows = []
        for nm, feats in VARIANTS.items():
            Phi = design(feats, ev); th = fit_node(Phi[tr], q[tr], y[tr])
            rows.append(dict(model=nm, **score(y[va], predict_node(th, Phi[va], q[va]))))
            print(f"{nm:40s} validation log-loss {rows[-1]['logloss']:.5f}  AUROC {rows[-1]['AUROC']:.4f}", flush=True)
        pd.DataFrame(rows).to_csv(RESULTS / "mortality_validation_mimic_iv.csv", index=False)
    if stage == "test":
        idc, evc, yc = cohort("carevue")
        qc = terminal_posterior(spec, P, MODELLING["carevue"]).loc[idc].to_numpy()
        out = {}
        for i, (nm, feats) in enumerate(VARIANTS.items()):
            th = fit_node(design(feats, ev), q, y)
            out[nm] = predict_node(th, design(feats, evc), qc)
            np.savez(RESULTS / f"mortality_node_params_{i}.npz", theta=th, feats=np.array(feats), name=nm)
        B = pd.read_csv(RESULTS / "baseline_predictions_carevue.csv").set_index("icustayid").loc[idc]
        for c in B.columns:
            if c != "y":
                out[c] = B[c].to_numpy()
        S = pd.read_csv(COHORT["carevue"].parent / SEVERITY["carevue"]).set_index("icustay_id").loc[idc]
        mm = lambda x: (x - np.nanmin(x)) / (np.nanmax(x) - np.nanmin(x))
        ranks = {"SAPS-II (rank only)": mm(S.sapsii.to_numpy(float)), "OASIS (rank only)": mm(S.oasis.to_numpy(float))}
        pd.DataFrame({"icustayid": idc, "y": yc, **out}).to_csv(RESULTS / "mortality_predictions_carevue.csv", index=False)
        R = bootstrap(yc, {**out, **ranks}, ref=REF); R.to_csv(RESULTS / "mortality_carevue_bootstrap.csv", index=False)
        cal = pd.DataFrame([dict(model=k, **calibration_intercept_slope(yc, p), **metrics(yc, p)) for k, p in out.items()])
        cal.to_csv(RESULTS / "mortality_carevue_calibration.csv", index=False)
        pd.set_option("display.width", 220)
        print(cal[["model", "AUROC", "PRAUC", "Brier", "ECE", "cal_slope", "O_over_E"]].round(4).to_string(index=False))
        print(R[R.metric == "AUROC"][["method", "value", "ci_lo", "ci_hi", "diff_vs_ref", "p_vs_ref"]].round(4).to_string(index=False))
