"""Warm-start a structure from the fit of a smaller one (Section 2.3).

Each old table is broadcast over the axis the new structure adds, with its additive term set to zero, so that EM
starts from the fit it came from instead of a random point.

    python -m learning.warm_start <from> <new> [seed]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pickle

import numpy as np

from ctadbn import additive as ad, dbn

src, new = sys.argv[1], sys.argv[2]; seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
s0, _, _, _ = ad.load_spec(src); s1, _, add, _ = ad.load_spec(new); P0 = pickle.load(open(ad.mfile(src, seed), "rb"))["P"]; P = {}
o0 = {f["share"]: f["obs"] for f in s0}
for f in s1:
    sh = f["share"]; old = P0[sh]
    if f["obs"] == o0.get(sh): P[sh] = old; continue
    extra = [o for o in f["obs"] if o not in o0[sh]]; assert len(extra) == 1 and f["obs"][-1] == extra[0] and f["latent"]
    P[sh] = np.repeat(old[..., None, :, :], dbn.SIZE[extra[0][0]], axis=-3)
pickle.dump(dict(P=P, W={}, LL=[], done=False), open(ad.mfile(new, seed), "wb")); print("init", new, seed)
