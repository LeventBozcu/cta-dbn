"""Package the fitted model into model/ and check that it reproduces the reported numbers.

Writes the conditional probability tables, the learned structure and a short description into one npz file, copies the
mortality node's coefficients beside it, and then reloads the package through ctadbn.fitted alone to confirm that it
gives the same one-step log-loss and the same mortality AUROC as the evaluation run.

  python -m learning.package_model
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import os
import shutil
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ctadbn import data, dbn, fitted as fm
from ctadbn.data import MODELLING, NAMES9, SC
from ctadbn.mortality import K, cohort, final_dbn
from ctadbn.paths import MODEL, RESULTS, SPECS

TAG = os.environ.get("CTADBN_TAG", "final")
spec, P, f, ll = final_dbn(tag=TAG)
seed = int(Path(f).stem.split("_s")[-1])
J = json.load(open(SPECS / f"linkspec_{TAG}.json" if (SPECS / f"linkspec_{TAG}.json").exists() else SPECS / f"spec_{TAG}.json"))

meta = dict(model="CTA-DBN: structural-EM dynamic Bayesian network with additive links between variables and own-history "
                  "terms, treatments as inputs, K = 8 latent severity levels, logistic mortality node",
            fitted=time.strftime("%Y-%m-%d"),
            training="MIMIC-IV, 4-hour windows; see the article, Section 2.1",
            source_fit=Path(f).name, training_LL=ll, em="exact forward-backward EM, BDeu pseudo-counts, threshold 1e-5; best of 5 starts",
            mortality_label="in-hospital death",
            n_params_transition=int(sum(np.prod(v.shape[:-1]) * (v.shape[-1] - 1) for k, v in P.items() if k not in ("IV", "VP", "B"))))
if "additive" in J:      # Eq. (2): a tabular core over the own lag (and fluid for MAP and CFB) times H, plus 16 parameters per link
    add = {int(k): v for k, v in J["additive"].items()}
    core = lambda c: 5 * (5 if c in (1, 7) else 1) * K * 4
    meta["n_params_transition"] -= int(sum(np.prod(P[f"x{c}_next"].shape[:-1]) * 4 - core(c)
                                           - sum(4 * (dbn.SIZE[z] - 1) for z in add[c]) for c in add))
    meta["links_between_variables"] = [f"{NAMES9[SC.index(z)]}->{NAMES9[SC.index(c)]}" for c in add for z in add[c] if z in SC]
    meta["own_history_terms"] = [f"{NAMES9[z - 13]}(t-1)->{NAMES9[SC.index(c)]}" for c in add for z in add[c] if z >= 13]

MODEL.mkdir(parents=True, exist_ok=True)
np.savez(MODEL / "cta_dbn_final.npz", spec_json=json.dumps(J), meta_json=json.dumps(meta), K=K,
         **{f"cpt__{k}": v for k, v in P.items()})
shutil.copy(RESULTS / "mortality_node_params_0.npz", MODEL / "mortality_node.npz")

# verification, through the packaged interface only
M = fm.load()
D, T = fm.prepare(pd.read_csv(MODELLING["carevue"]))
alpha, prior = fm.filter_posterior(M, D)
pred = fm.one_step(M, D, alpha, prior)
first = np.zeros(len(D["V"]), bool); first[D["start"]] = True; rows = np.where(~first)[0]
ll9 = np.mean([-np.log(pred[rows, j, D["V"][rows, c]] + data.EPS).mean() for j, c in enumerate(SC)]) * 9
ref = pd.read_csv(RESULTS / f"eval_dbn_{TAG}_K{K}_s{seed}.csv").LL_sum9.iloc[0]
ids, ev, y = cohort("carevue")
auc = roc_auc_score(y, fm.mortality(M, D, T, alpha).loc[ids].to_numpy())
ref_auc = pd.read_csv(RESULTS / "mortality_carevue_calibration.csv").set_index("model").loc["CTA-DBN", "AUROC"]
print(f"packaged model: sum of per-variable one-step log-losses {ll9:.4f} (evaluation run {ref:.4f}); "
      f"mortality AUROC {auc:.4f} (evaluation run {ref_auc:.4f})")
assert abs(ll9 - ref) < 1e-6 and abs(auc - ref_auc) < 1e-6
print("verified; model/ now holds:", sorted(os.listdir(MODEL)))
