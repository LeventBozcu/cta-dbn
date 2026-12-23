"""Simulating trajectories and treatment strategies with the fitted model (Section 2.4).

Each 4-hour step draws the next latent state from its transition table and then every state variable from its own
table given the latent state; all state parents are at lag 1, so the variables are conditionally independent within
a window. Treatments after the first window are either held at a fixed level or drawn from the model's treatment
tables (usual care). All strategies use the same random numbers, so differences between them are not sampling noise.

    python -m inference.simulate prep           filter the cohort once and cache it (patient level, stays local)
    python -m inference.simulate check          sampler against the exact one-step query of Eq. (5)
    python -m inference.simulate A              24 hours from each stay's first window, recorded treatments (Fig. 2a)
    python -m inference.simulate B policy       strategies followed by usual care (Fig. 3c)
    python -m inference.simulate B fixed        strategies held for 24 hours (Fig. 3c)
    python -m inference.simulate calib          simulated against observed recovery (Fig. 2b)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ctadbn import dbn, fitted as fm
from ctadbn.data import MODELLING
from ctadbn.paths import CACHE, RESULTS

PREP = str(CACHE / "sim_prep.npz")
OUT = str(RESULTS)

SC = dbn.STATE_COLS                      # 0 AL 1 MAP 2 PF 3 SC 4 PC 5 GCS 6 TB 7 CFB 10 SOFA
NAMES = ["AL", "MAP", "PF", "SC", "PC", "GCS", "TB", "CFB", "SOFA"]
HOR = 6                                   # 6 windows = 24 h
M = fm.load(); K = M["K"]; P = M["P"]
FAM = {f["child"]: f for f in M["spec"] if f["rows"] == "next" and f["child"] != "H"}
for c in SC:
    assert all(lag == 1 for _, lag in FAM[c]["obs"]) and FAM[c]["latent"]


def sample_cat(p, u):
    """p (n, m) rows sum to 1; u (n,) uniforms -> category index."""
    return np.minimum((u[:, None] > np.cumsum(p, 1)).sum(1), p.shape[1] - 1)


def step(X, H, U):
    """One 4-h step. X (n, 13) current window incl. treatments in cols 8, 9; H (n,) latent at t; U (n, 12) uniforms."""
    Hn = sample_cat(P["H_next"][X[:, 8], X[:, 9], H], U[:, 0])
    Xn = X.copy()
    for j, c in enumerate(SC):
        f = FAM[c]
        idx = tuple(X[:, col] for col, _ in f["obs"]) + (Hn,)
        Xn[:, c] = sample_cat(P[f["share"]][idx], U[:, 1 + j])
    if X.shape[1] > 13:                                   # own-history columns: each state and treatment one window earlier
        for j, c in enumerate(SC): Xn[:, 13 + j] = X[:, c]
        Xn[:, 22], Xn[:, 23] = X[:, 8], X[:, 9]
    return Xn, Hn


def policy(X, U):
    """usual care: the model's treatment-policy CPTs."""
    iv = sample_cat(P["IV"][X[:, 1], X[:, 7]], U[:, 10])
    vp = sample_cat(P["VP"][X[:, 0], X[:, 1]], U[:, 11])
    return iv, vp


def prep(cohort="carevue"):
    df = pd.read_csv(MODELLING["carevue" if cohort == "carevue" else "mimic_iv"])
    D, T = fm.prepare(df)
    alpha, prior = fm.filter_posterior(M, D)
    V = D["V"]; segL = D["L"][D["seg"]]
    last = np.zeros(len(V), bool); last[D["start"] + D["L"] - 1] = True
    pos = np.arange(len(V)) - D["start"][D["seg"]]            # position within segment
    np.savez_compressed(PREP if cohort == "carevue" else PREP.replace(".npz", "_iv.npz"), V=V, alpha=alpha, seg=D["seg"], start=D["start"], L=D["L"], segL=segL, last=last, pos=pos,
                        stay=T.icustayid.to_numpy(), mort=T.hosp_mort.to_numpy())
    print("cached", V.shape, "segments", len(D["start"]))


def load_prep(cohort="carevue"):
    Z = np.load(PREP if cohort == "carevue" else PREP.replace(".npz", "_iv.npz"))
    return {k: Z[k] for k in Z.files}


def run(V0, alpha0, S, seed, treat0, after, obs_treat=None):
    """Simulate HOR steps from start windows. V0 (n, 13) start windows; alpha0 (n, K) filtered posterior at the start.
    treat0: (iv, vp) arrays for the start window. after: 'policy' | 'fixed' | 'observed' (obs_treat (n, HOR, 2), -1 = use policy).
    Returns dict of per-start predicted distributions: dist (n, HOR, 9, 5), and H marginals (n, HOR, K)."""
    n = len(V0); rng = np.random.default_rng(seed)
    X = np.repeat(V0, S, 0); X[:, 8] = np.repeat(treat0[0], S); X[:, 9] = np.repeat(treat0[1], S)
    H = sample_cat(np.repeat(alpha0, S, 0), rng.random(n * S))
    dist = np.zeros((n, HOR, 9, 5), np.float32); hm = np.zeros((n, HOR, K), np.float32)
    fixed = (X[:, 8].copy(), X[:, 9].copy())
    for k in range(HOR):
        U = rng.random((n * S, 12))
        X, H = step(X, H, U)
        for j, c in enumerate(SC):
            dist[:, k, j] = np.bincount(np.repeat(np.arange(n), S) * 5 + X[:, c], minlength=n * 5).reshape(n, 5) / S
        hm[:, k] = np.bincount(np.repeat(np.arange(n), S) * K + H, minlength=n * K).reshape(n, K) / S
        if after == "fixed":
            X[:, 8], X[:, 9] = fixed
        else:
            iv, vp = policy(X, U)
            if after == "observed":
                ot = np.repeat(obs_treat[:, k], S, 0); use = ot[:, 0] >= 0
                iv = np.where(use, ot[:, 0], iv); vp = np.where(use, ot[:, 1], vp)
            X[:, 8], X[:, 9] = iv, vp
    return dict(dist=dist, hm=hm)


def pool_rows(Z):
    return np.where((Z["segL"] >= 12) & (~Z["last"]) & (Z["V"][:, 1] <= 1))[0]


def check():
    Z = load_prep(); V, alpha = Z["V"], Z["alpha"]; rows = pool_rows(Z); print("pool", len(rows))
    D = dict(V=V, start=Z["start"], L=Z["L"], seg=Z["seg"])
    for iv, vp in [(0, 0), (2, 0), (0, 2), (V[rows, 8], V[rows, 9])]:
        ivv = np.broadcast_to(iv, rows.shape).astype(int); vpv = np.broadcast_to(vp, rows.shape).astype(int)
        exact = fm.whatif(M, D, alpha, rows, ivv, vpv)[:, 2:].sum(1).mean()
        sim = run(V[rows], alpha[rows], 200, 1, (ivv, vpv), "policy")["dist"][:, 0, 1, 2:].sum(1).mean()
        print(f"IV {np.unique(ivv)[:3]} VP {np.unique(vpv)[:3]}: exact P(MAP>=65) {exact:.4f}  simulated {sim:.4f}")


def auroc(y, s):
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan


EVENTS = {"MAP < 65 mmHg": (1, lambda b: b <= 1), "SOFA >= 10": (8, lambda b: b == 4), "Lactate >= 4 mmol/L": (0, lambda b: b >= 3)}


def analysis_A(S=200):
    Z = load_prep(); V, alpha = Z["V"], Z["alpha"]; st, L = Z["start"], Z["L"]
    n = len(st)
    obs_tr = -np.ones((n, HOR, 2), int)          # treatments of window k (k = 1..HOR) after the start, when observed
    for k in range(1, HOR + 1):
        ok = L > k
        obs_tr[ok, k - 1] = V[st[ok] + k][:, [8, 9]]
    t0 = time.time()
    R = run(V[st], alpha[st], S, 7, (V[st, 8], V[st, 9]), "observed", obs_tr)
    print("simulated", n, "stays in", round(time.time() - t0, 1), "s")
    rows, dist_rows = [], []
    for k in range(1, HOR + 1):
        ok = np.where(L > k)[0]; obs = V[st[ok] + k]
        for j, c in enumerate(SC):
            pred = R["dist"][ok, k - 1, j]; o = obs[:, c]
            freq = np.bincount(o, minlength=5) / len(o); pm = pred.mean(0)
            m = 0.5 * (freq + pm)
            js = 0.5 * np.sum(freq * np.log((freq + 1e-12) / (m + 1e-12))) + 0.5 * np.sum(pm * np.log((pm + 1e-12) / (m + 1e-12)))
            ll_model = -np.mean(np.log(np.clip(pred[np.arange(len(o)), o], 1e-3, 1)))
            ll_marg = -np.mean(np.log(np.clip(freq[o], 1e-3, 1)))
            dist_rows.append(dict(hours=4 * k, variable=NAMES[j], n=len(o), js=js, logloss_model=ll_model, logloss_marginal=ll_marg,
                                  mean_bin_obs=o.mean(), mean_bin_pred=(pred * np.arange(5)).sum(1).mean(),
                                  **{f"obs_{b}": freq[b] for b in range(5)}, **{f"pred_{b}": pm[b] for b in range(5)}))
        for ev, (j, fn) in EVENTS.items():
            c = SC[j]; y = fn(V[st[ok] + k, c]).astype(int)
            p = R["dist"][ok, k - 1, j][:, [b for b in range(5) if fn(b)]].sum(1)
            now = fn(V[st[ok], c]).astype(int)
            rows.append(dict(hours=4 * k, event=ev, n=len(ok), observed_rate=y.mean(), predicted_rate=p.mean(),
                             auroc_model=auroc(y, p), auroc_same_as_now=auroc(y, now), brier_model=np.mean((p - y) ** 2),
                             brier_same_as_now=np.mean((now - y) ** 2)))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "sim_multistep_events.csv"), index=False)
    pd.DataFrame(dist_rows).to_csv(os.path.join(OUT, "sim_multistep_distributions.csv"), index=False)
    print(pd.DataFrame(rows).round(3).to_string())


STRATS = {"none": (0, 0), "fluid": (2, 0), "vasopressor": (0, 2), "both": (2, 2)}


def h_order():
    """latent states ordered by expected first-window SOFA bin (a severity reading of H)."""
    es = P["x10_first"] @ np.arange(5)
    return np.argsort(es), es


def analysis_B(mode="policy", S=200):
    modes = (mode,)
    Z = load_prep(); V, alpha = Z["V"], Z["alpha"]; rows = pool_rows(Z); n = len(rows)
    sofa = V[rows, 10]; grp = np.select([sofa <= 2, sofa == 3], ["SOFA < 6", "SOFA 6-9"], "SOFA >= 10")
    al, cfb = V[rows, 0], V[rows, 7]
    phen = {"Early sepsis (SOFA < 6, lactate < 2)": (sofa <= 2) & (al <= 1), "High lactate (>= 4 mmol/L)": al >= 3,
            "Fluid overload (balance >= 3 L)": cfb == 4}
    groups = {g: grp == g for g in ["SOFA < 6", "SOFA 6-9", "SOFA >= 10"]}
    groups.update(phen); groups["All hypotensive windows"] = np.ones(n, bool)
    out = []
    obs_now = (V[rows, 8], V[rows, 9])
    for mode in modes:
        arms = dict(STRATS); arms["actual"] = None
        for arm, tr in arms.items():
            if arm == "actual" and mode == "fixed":
                continue
            t0 = time.time()
            treat0 = obs_now if tr is None else (np.full(n, tr[0]), np.full(n, tr[1]))
            R = run(V[rows], alpha[rows], S, 11, treat0, mode)       # same seed: common random numbers across arms
            for g, msk in groups.items():
                for k in range(HOR):
                    d = R["dist"][msk, k]
                    out.append(dict(mode=mode, arm=arm, group=g, n=int(msk.sum()), hours=4 * (k + 1),
                                    p_map65=d[:, 1, 2:].sum(1).mean(), mean_sofa_bin=(d[:, 8] * np.arange(5)).sum(1).mean(),
                                    p_sofa10=d[:, 8, 4].mean(), p_lactate4=d[:, 0, 3:].sum(1).mean()))
            print(mode, arm, round(time.time() - t0, 1), "s", flush=True)
    res = pd.DataFrame(out)
    # observed outcomes in the pool (for the actual arm), where the window exists
    obs = []
    for g, msk in groups.items():
        for k in range(1, HOR + 1):
            r = rows[msk]; ok = Z["pos"][r] + k < Z["segL"][r]
            vk = V[r[ok] + k]
            obs.append(dict(group=g, hours=4 * k, n_obs=int(ok.sum()), obs_p_map65=(vk[:, 1] >= 2).mean(),
                            obs_mean_sofa_bin=vk[:, 10].mean(), obs_p_lactate4=(vk[:, 0] >= 3).mean()))
    res = res.merge(pd.DataFrame(obs), on=["group", "hours"], how="left")
    res.to_csv(os.path.join(OUT, f"sim_strategies_{mode}.csv"), index=False)
    # latent-severity profile at the decision window, by group
    order, es = h_order()
    hp = [dict(group=g, n=int(m.sum()), **{f"H{r + 1}": alpha[rows[m]][:, order[r]].mean() for r in range(K)}) for g, m in groups.items()]
    pd.DataFrame(hp).to_csv(os.path.join(OUT, "sim_latent_severity.csv"), index=False)
    pd.DataFrame(dict(H_rank=np.arange(1, K + 1), state=order, expected_first_sofa_bin=es[order])).to_csv(
        os.path.join(OUT, "sim_latent_state_order.csv"), index=False)
    print({g: int(m.sum()) for g, m in groups.items()})


def calib(S=200, cohort="carevue", nmax=None):
    """Calibration with the treatments actually given, on matched rows: (1) hypotensive pool and its groups;
    (2) all stays from the first window, split by the start condition. nmax: random subsample of start rows (MIMIC-IV)."""
    Z = load_prep(cohort); V, alpha = Z["V"], Z["alpha"]; out = []
    sub = lambda r: r if nmax is None or len(r) <= nmax else np.sort(np.random.default_rng(3).choice(r, nmax, replace=False))
    def obs_treat(r):
        o = -np.ones((len(r), HOR, 2), int)
        for k in range(1, HOR + 1):
            ok = Z["pos"][r] + k < Z["segL"][r]; o[ok, k - 1] = V[r[ok] + k][:, [8, 9]]
        return o
    rows = sub(pool_rows(Z)); sofa = V[rows, 10]; al, cfb = V[rows, 0], V[rows, 7]
    groups = {"All hypotensive windows": np.ones(len(rows), bool), "SOFA < 6": sofa <= 2, "SOFA 6-9": sofa == 3,
              "SOFA >= 10": sofa == 4, "Early sepsis (SOFA < 6, lactate < 2)": (sofa <= 2) & (al <= 1),
              "High lactate (>= 4 mmol/L)": al >= 3, "Fluid overload (balance >= 3 L)": cfb == 4}
    R = run(V[rows], alpha[rows], S, 11, (V[rows, 8], V[rows, 9]), "observed", obs_treat(rows))
    for g, m in groups.items():
        r = rows[m]; d = R["dist"][m]
        for k in range(1, HOR + 1):
            ok = Z["pos"][r] + k < Z["segL"][r]; vk = V[r[ok] + k]; dk = d[ok, k - 1]
            p = dk[:, 1, 2:].sum(1); y = (vk[:, 1] >= 2).astype(int)
            out.append(dict(data=cohort, cohort="hypotensive pool", group=g, hours=4 * k, n=int(ok.sum()), pred_p_map65=p.mean(), obs_p_map65=y.mean(),
                            auroc_map65=auroc(y, p), pred_mean_sofa=(dk[:, 8] * np.arange(5)).sum(1).mean(), obs_mean_sofa=vk[:, 10].mean(),
                            pred_p_lactate4=dk[:, 0, 3:].sum(1).mean(), obs_p_lactate4=(vk[:, 0] >= 3).mean()))
    st = sub(Z["start"]); R = run(V[st], alpha[st], S, 7, (V[st, 8], V[st, 9]), "observed", obs_treat(st))
    starts = {"All stays": np.ones(len(st), bool), "Start MAP < 65": V[st, 1] <= 1, "Start SOFA >= 10": V[st, 10] == 4,
              "Start lactate >= 4": V[st, 0] >= 3}
    for g, m in starts.items():
        r = st[m]; d = R["dist"][m]
        for k in range(1, HOR + 1):
            ok = Z["pos"][r] + k < Z["segL"][r]; vk = V[r[ok] + k]; dk = d[ok, k - 1]
            p = dk[:, 1, 2:].sum(1); y = (vk[:, 1] >= 2).astype(int)
            out.append(dict(data=cohort, cohort="first window", group=g, hours=4 * k, n=int(ok.sum()), pred_p_map65=p.mean(), obs_p_map65=y.mean(),
                            auroc_map65=auroc(y, p), pred_mean_sofa=(dk[:, 8] * np.arange(5)).sum(1).mean(), obs_mean_sofa=vk[:, 10].mean(),
                            pred_p_lactate4=dk[:, 0, 3:].sum(1).mean(), obs_p_lactate4=(vk[:, 0] >= 3).mean()))
    res = pd.DataFrame(out); res.to_csv(os.path.join(OUT, f"sim_calibration_{cohort}.csv"), index=False)
    print(res[res.hours.isin([4, 12, 24])].round(3).to_string())


if __name__ == "__main__":
    a = sys.argv[1]
    if a == "prep_iv":
        prep("mimiciv")
    elif a == "calib_iv":
        calib(cohort="mimiciv", nmax=6000)
    elif a == "B":
        analysis_B(sys.argv[2] if len(sys.argv) > 2 else "policy")
    else:
        {"prep": prep, "check": check, "A": analysis_A, "calib": calib}[a]()
