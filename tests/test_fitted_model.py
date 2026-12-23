"""A check of the packaged model on synthetic trajectories, with no patient data.

Builds a few short stays of invented levels, runs them through ctadbn.fitted and checks the properties the article's
equations imply: the filtered latent state is a distribution over the eight severity levels, every one-step prediction
of Eq. (1) is a distribution over the five levels of each variable, the what-if query of Eq. (5) answers for the
window that follows the one intervened on, and the mortality node of Eq. (3) returns one probability per stay. It
needs model/ and nothing else.

  python -m tests.test_fitted_model
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from ctadbn import fitted as fm

STAYS, WINDOWS = 4, 6
RNG = np.random.default_rng(0)


def synthetic():
    """One row per stay and 4-hour window, in the layout of a modelling file. The levels are drawn at random."""
    rows = []
    for i in range(STAYS):
        for b in range(1, WINDOWS + 1):
            rows.append(dict(icustayid=9000 + i, bloc=b,
                             **{c: int(RNG.integers(0, 5)) for c in fm.STATE[:8]},
                             SOFA=int(RNG.integers(0, 5)),
                             action=int(fm.action_code(RNG.choice([0, 400, 1500]), RNG.choice([0.0, 0.1, 0.5]))),
                             age=int(RNG.integers(0, 5)), gender=int(RNG.integers(0, 2)), CI=int(RNG.integers(0, 5))))
    return pd.DataFrame(rows)


def main():
    M = fm.load()
    assert M["K"] == 8, M["K"]
    D, T = fm.prepare(synthetic())
    assert D["V"].shape == (STAYS * WINDOWS, 24), D["V"].shape
    assert list(D["L"]) == [WINDOWS] * STAYS

    alpha, prior = fm.filter_posterior(M, D)
    assert alpha.shape == (STAYS * WINDOWS, M["K"])
    assert np.allclose(alpha.sum(1), 1) and (alpha >= 0).all()
    assert np.allclose(prior.sum(1), 1)

    pred = fm.one_step(M, D, alpha, prior)
    first = np.zeros(len(D["V"]), bool); first[D["start"]] = True
    later = ~first
    assert pred.shape == (STAYS * WINDOWS, 9, 5)
    assert np.allclose(pred[later].sum(2), 1) and (pred[later] >= 0).all()
    assert np.isnan(pred[first]).all(), "a stay's first window has no predecessor to predict from"

    rows = np.where(later)[0][:STAYS] - 1                     # windows that are followed by another window
    fluid = fm.whatif(M, D, alpha, rows, iv=3, vp=0)          # 1-2 L of fluid in these windows
    none = fm.whatif(M, D, alpha, rows, iv=0, vp=0)
    assert fluid.shape == (len(rows), 5) and np.allclose(fluid.sum(1), 1) and np.allclose(none.sum(1), 1)
    contrast = (fluid[:, 1:].sum(1) - none[:, 1:].sum(1))
    assert np.isfinite(contrast).all() and (np.abs(contrast) <= 1).all()

    risk = fm.mortality(M, D, T, alpha)
    assert len(risk) == STAYS and ((risk > 0) & (risk < 1)).all()

    print(f"model/ loaded: {M['meta']['model']}")
    print(f"synthetic check on {STAYS} stays of {WINDOWS} windows: filtering, one-step prediction, what-if query and "
          f"mortality node all well formed")
    print(f"mean contrast of 1-2 L of fluid on P(next MAP >= 65 mmHg) over these invented windows: {contrast.mean():+.3f} "
          "(invented input, not a result)")


if __name__ == "__main__":
    main()
