"""Structures for the ablation and initialisation checks (Tables S5 and S6).

    coreonly     the table core crossed with the latent state, no links and no memory
    memoryonly   the core plus each variable's own level one window earlier, no links between variables
    emptystart   a Stage 1 start with no links at all, instead of the conference structure

    python -m learning.ablation_specs
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ctadbn import additive as ad, dbn, search

_, _, _, tr = ad.load_spec("stage2")
ad.save_spec("memoryonly", {c: [13 + j] for j, c in enumerate(ad.SC)}, tr)
ad.save_spec("coreonly", {c: [] for c in ad.SC}, tr)
search.save_spec("emptystart", {c: [(c, 1)] for c in dbn.STATE_COLS}, {c: True for c in dbn.STATE_COLS}, [(8, 1), (9, 1)])
print("specs saved; gx trans_obs:", tr)
