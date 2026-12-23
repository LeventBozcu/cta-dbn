"""Logistic regression and a gradient-boosted decision tree for mortality (Table 4).

Both use the same last-window inputs and baseline covariates as the mortality node of Eq. (3): the nine state levels,
the two treatment levels and the SOFA level of a stay's last window, with age, sex and the Charlson index. Logistic
regression takes them one-hot encoded, the tree takes the level codes. Both are fitted on the development cohort and
scored once on the external cohort, which keeps the comparison of Table 4 on the same footing as the model.

  python -m evaluation.mortality_baselines select     80/20 split of the development cohort, validation log-loss
  python -m evaluation.mortality_baselines test       refit on all of it, predictions for the external cohort
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

from ctadbn.mortality import INPUTS, cohort
from ctadbn.paths import RESULTS

COLUMNS = INPUTS + ["AGE", "SEX", "CCI"]


def matrix(ev, rows=None):
    X = np.column_stack([ev[f] for f in COLUMNS])
    return X if rows is None else X[rows]


def fit_predict(Xtr, ytr, Xte):
    enc = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False).fit(Xtr)
    lr = LogisticRegression(max_iter=5000).fit(enc.transform(Xtr), ytr).predict_proba(enc.transform(Xte))[:, 1]
    gb = GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=3,
                                    random_state=1).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    return {"LR": lr, "GBDT": gb}


def score(y, p):
    return dict(logloss=log_loss(y, np.clip(p, 1e-12, 1 - 1e-12)), AUROC=roc_auc_score(y, p), Brier=brier_score_loss(y, p))


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "test"
    ids, ev, y = cohort("mimic_iv"); X = matrix(ev)
    if stage == "select":
        tr, va = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=1)
        P = fit_predict(X[tr], y[tr], X[va])
        T = pd.DataFrame([dict(model=k, **score(y[va], p)) for k, p in P.items()])
        T.to_csv(RESULTS / "baseline_validation_mimic_iv.csv", index=False)
        print(T.round(5).to_string(index=False))
    if stage == "test":
        idc, evc, yc = cohort("carevue")
        P = fit_predict(X, y, matrix(evc))
        pd.DataFrame({"icustayid": idc, "y": yc, **P}).to_csv(RESULTS / "baseline_predictions_carevue.csv", index=False)
        print(pd.DataFrame([dict(model=k, **score(yc, p)) for k, p in P.items()]).round(4).to_string(index=False))
