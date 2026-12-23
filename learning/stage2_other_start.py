"""Repeat the Stage 2 link search from another EM start (Table S5c).

Five EM starts were fitted for the Stage 1 structure. The link search is repeated here from two of the other starts,
to show how much of the learned structure depends on where EM began: 25 of the 30 links are found every time.

    python -m learning.stage2_other_start <new tag> <seed>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pickle

from ctadbn import additive as ad, data, dbn, search

new, seed = sys.argv[1], int(sys.argv[2])
spec0, _, _, tr = search.load_spec("stage1"); P0 = pickle.load(open(search.mfile("stage1", ad.K, seed), "rb"))["P"]
D = data.load("mimic_iv"); _, o = dbn.estep(spec0, P0, D, ad.K, keep_post=True); g, xi = o["gamma"], o["xi"]
add, R = ad.search(D, g, {c: [] for c in ad.SC}, True, prog=str(ad.C / f"linksearch_progress_r2s{seed}_to_{new}{data.SUFFIX}.json"))
ad.save_spec(new, add, tr); spec = ad.load_spec(new)[0]
if not ad.mfile(new, seed).exists():
    P, W = ad.warm(spec, P0, D, g, xi, add); pickle.dump(dict(P=P, W=W, LL=[], done=False), open(ad.mfile(new, seed), "wb"))
R.to_csv(ad.RESULTS / f"linksearch_r2s{seed}_to_{new}{data.SUFFIX}.csv", index=False); print("saved", new, seed)
