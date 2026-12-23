"""Table S2: why Stage 1 keeps so few links between variables.

Scores every single-link addition to each family of the Stage 1 model: the change in expected training log-likelihood,
the BIC penalty, the change in BIC and a 5-fold held-out score, with and without the latent parent. This is the
evidence behind the remark in Section 4 that links which help the training fit do not survive the penalty.

  python -m evaluation.link_diagnostics
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pickle
import time

import numpy as np
import pandas as pd

from ctadbn import data, dbn, search
from ctadbn.paths import RESULTS

t0 = time.time(); K = 8; spec, pn, ln, tr = search.load_spec("stage1"); S = pickle.load(open(search.mfile("stage1", K, 0), "rb"))
D = data.load("mimic_iv"); V = D["V"]; nr = data.next_rows(D); _, o = dbn.estep(spec, S["P"], D, K, keep_post=True); g = o["gamma"]
fold = search.fold_ids(D, nr); n = len(nr); print("estep", round(time.time() - t0), "s; transitions", n, flush=True)
NM = dict(zip(dbn.STATE_COLS, data.NAMES9)); NM.update({8: "IV", 9: "VP"}); rows = []
for c in dbn.STATE_COLS:
    base = pn[c]
    for lat in (True, False):
        b_bic, b_ll, b_k = search.score_x(V, nr, c, base, lat, g, K); b_cv = search.score_x_cv(V, nr, c, base, lat, g, K, fold)[0]
        for a in search.CAND_X:
            if a in base: continue
            s_bic, s_ll, s_k = search.score_x(V, nr, c, base + [a], lat, g, K); s_cv = search.score_x_cv(V, nr, c, base + [a], lat, g, K, fold)[0]
            rows.append(dict(child=NM[c], parent=NM[a[0]], latent=lat, d_ll=s_ll - b_ll, d_k=s_k - b_k, d_pen=0.5 * (s_k - b_k) * np.log(n),
                             d_bic=s_bic - b_bic, d_cv=s_cv - b_cv))
R = pd.DataFrame(rows); R.to_csv(RESULTS / f"link_diagnostics{data.SUFFIX}.csv", index=False)
for lat in (True, False):
    T = R[R.latent == lat]
    print(f"latent parent kept={lat}: candidate arcs {len(T)}; train-LL gain > 0: {(T.d_ll > 0).sum()}; BIC gain > 0: {(T.d_bic > 0).sum()}; held-out gain > 0: {(T.d_cv > 0).sum()}; params per arc (median) {T.d_k.median():.0f}")
T = R[R.latent].sort_values("d_cv", ascending=False); pd.set_option("display.width", 200)
print(T.head(25).round(1).to_string(index=False)); print(f"{time.time() - t0:.0f}s")
