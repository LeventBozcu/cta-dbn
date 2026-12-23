"""Dynamic Bayesian network with discrete states and one latent severity state (Section 2.2, Eq. 1).

A model is a list of families. Each family is one conditional probability table (CPT): a child, the rows it applies to
(a stay's first window or any later one), its observed parents as (column, lag) pairs, and whether the latent state H
is a parent. Columns of the data matrix V:
    0 AL  1 MAP  2 PF  3 SC  4 PC  5 GCS  6 TB  7 CFB  8 IV  9 VP  10 SOFA  12 baseline B
    13-21 each state variable one window earlier, 22-23 IV and VP one window earlier (level 5 = no earlier window)
Because H is the only hidden variable per window, inference is exact forward-backward over H, with every other
variable an emission or an input. The M-step normalises expected counts with BDeu pseudo-counts 1/prod(table shape).
"""
import numpy as np
import scipy.sparse as sp

SIZE = {c: 5 for c in range(12)}; SIZE[12] = 50; SIZE.update({c: 6 for c in range(13, 24)})
STATE_COLS = [0, 1, 2, 3, 4, 5, 6, 7, 10]

def fam(name, child, rows, obs, latent, tag, share=None):
    return dict(name=name, child=child, rows=rows, obs=list(obs), latent=latent, tag=tag, share=share or name)

def shape(f, K):
    s = [SIZE[c] for c, _ in f["obs"]]
    if f["child"] == "H": return tuple(s + ([K] if f["rows"] == "next" else []) + [K])
    return tuple(s + ([K] if f["latent"] else []) + [SIZE[f["child"]]])

def init(spec, K, seed):
    shp = {}
    for f in spec: shp.setdefault(f["share"], shape(f, K))
    rs = np.random.RandomState(seed); P = {}
    for k, s in shp.items(): R = rs.random_sample(s) + 0.05; P[k] = R / R.sum(-1, keepdims=True)
    return P

def rowsets(D):
    n = len(D["V"]); first = np.zeros(n, bool); first[D["start"]] = True
    return first, np.where(first)[0], np.where(~first)[0]

def cfg_index(f, V, rows, Vlag=None):
    """flat index of the observed-parent configuration; Vlag (optional) replaces the lag-1 source array."""
    Vl = V if Vlag is None else Vlag
    if not f["obs"]: return np.zeros(len(rows), int), 1
    vals = [(V[rows, c] if lag == 0 else (Vl[rows - 1, c] if Vlag is None else Vlag[rows - 1, c])) for c, lag in f["obs"]]
    sizes = [SIZE[c] for c, _ in f["obs"]]
    return np.ravel_multi_index(vals, sizes), int(np.prod(sizes))

def emissions(spec, P, D, K):
    V = D["V"]; n = len(V); first, fr, nr = rowsets(D)
    logE = np.zeros((n, K)); const = {}
    for f in spec:
        if f["child"] == "H": continue
        rows = fr if f["rows"] == "first" else nr; C = P[f["share"]]; cfg, nc = cfg_index(f, V, rows); x = V[rows, f["child"]]
        if f["latent"]:
            Cf = C.reshape(nc, K, -1); logE[rows] += np.log(Cf[cfg, :, x])
        else:
            Cf = C.reshape(nc, -1); v = np.zeros(n); v[rows] = np.log(Cf[cfg, x]); const[f["name"]] = v
    return logE, const

def h_init(spec, P, D, K, rows):
    f = [f for f in spec if f["child"] == "H" and f["rows"] == "first"][0]; cfg, nc = cfg_index(f, D["V"], rows)
    return P[f["share"]].reshape(nc, K)[cfg]

def h_trans(spec, P, D, K, rows, Vlag=None):
    f = [f for f in spec if f["child"] == "H" and f["rows"] == "next"][0]; cfg, nc = cfg_index(f, D["V"], rows, Vlag)
    return P[f["share"]].reshape(nc, K, K)[cfg], cfg, nc

def forward(spec, P, D, K, logE=None):
    """normalised filter alpha, one-step prior, log scale per row (log p(row emissions | past))."""
    if logE is None: logE, _ = emissions(spec, P, D, K)
    start, L = D["start"], D["L"]; m = logE.max(1, keepdims=True); E = np.exp(logE - m)
    alpha = np.zeros_like(E); prior = np.zeros_like(E); c = np.zeros(len(E))
    prior[start] = h_init(spec, P, D, K, start); a = prior[start] * E[start]; c[start] = a.sum(1); alpha[start] = a / c[start, None]
    for t in range(1, L.max()):
        r = start[L > t] + t; A, _, _ = h_trans(spec, P, D, K, r)
        p = np.einsum("ni,nij->nj", alpha[r - 1], A); prior[r] = p; a = p * E[r]; c[r] = a.sum(1); alpha[r] = a / c[r, None]
    return alpha, prior, np.log(c) + m[:, 0]

def estep(spec, P, D, K, keep_post=False):
    V, start, L = D["V"], D["start"], D["L"]; first, fr, nr = rowsets(D)
    logE, const = emissions(spec, P, D, K); m = logE.max(1, keepdims=True); E = np.exp(logE - m)
    alpha, prior, lc = forward(spec, P, D, K, logE)
    c = np.exp(lc - m[:, 0])
    beta = np.ones_like(E); counts = {k: np.zeros_like(v) for k, v in P.items()}
    ft = [f for f in spec if f["child"] == "H" and f["rows"] == "next"][0]; CT = counts[ft["share"]]; ncT = CT.size // (K * K); CTf = CT.reshape(ncT, K * K)
    xi_all = np.zeros((len(V), K, K), np.float32) if keep_post else None
    for t in range(L.max() - 1, 0, -1):
        r = start[L > t] + t; A, cfg, _ = h_trans(spec, P, D, K, r)
        eb = E[r] * beta[r]; beta[r - 1] = np.einsum("nij,nj->ni", A, eb) / c[r, None]
        xi = alpha[r - 1][:, :, None] * A * eb[:, None, :] / c[r, None, None]
        CTf += sp.csr_matrix((np.ones(len(r)), (cfg, np.arange(len(r)))), shape=(ncT, len(r))) @ xi.reshape(len(r), K * K)
        if keep_post: xi_all[r] = xi
    gamma = alpha * beta; gamma /= gamma.sum(1, keepdims=True)
    f0 = [f for f in spec if f["child"] == "H" and f["rows"] == "first"][0]; cfg, nc = cfg_index(f0, V, fr)
    counts[f0["share"]] += (sp.csr_matrix((np.ones(len(fr)), (cfg, np.arange(len(fr)))), shape=(nc, len(fr))) @ gamma[fr]).reshape(counts[f0["share"]].shape)
    for f in spec:
        if f["child"] == "H": continue
        rows = fr if f["rows"] == "first" else nr; cfg, nc = cfg_index(f, V, rows); x = V[rows, f["child"]]; nx = SIZE[f["child"]]
        key = cfg * nx + x
        if f["latent"]:
            N = (sp.csr_matrix((np.ones(len(rows)), (key, np.arange(len(rows)))), shape=(nc * nx, len(rows))) @ gamma[rows]).reshape(nc, nx, K)
            counts[f["share"]] += N.transpose(0, 2, 1).reshape(counts[f["share"]].shape)
        else:
            counts[f["share"]] += np.bincount(key, minlength=nc * nx).reshape(counts[f["share"]].shape)
    LL = float(lc.sum() + sum(v.sum() for v in const.values()))
    out = dict(LL=LL, LL_state=float(lc.sum() + sum(const[f["name"]].sum() for f in spec if f["name"] in const and f["tag"] == "state")))
    if keep_post: out.update(gamma=gamma.astype(np.float32), xi=xi_all)
    return counts, out

def mstep(P, counts, ess=1.0):
    return {k: (lambda X: X / X.sum(-1, keepdims=True))(C + ess / C.size) for k, C in counts.items()}

def n_params(spec, P, K, tags=("state", "latent")):
    seen, n = set(), 0
    for f in spec:
        if f["share"] in seen or f["tag"] not in tags: continue
        seen.add(f["share"]); s = P[f["share"]].shape; n += int(np.prod(s[:-1])) * (s[-1] - 1)
    return n

def em(spec, D, K, P=None, seed=0, max_iter=150, thresh=1e-5, budget=None, LL=None, verbose=False, save_cb=None):
    import time
    t0 = time.time(); P = P or init(spec, K, seed); LL = list(LL or []); done = False
    while not done:
        counts, o = estep(spec, P, D, K); P = mstep(P, counts)
        f = o["LL"]; conv = len(LL) > 0 and abs(f - LL[-1]) / ((abs(f) + abs(LL[-1])) / 2) < thresh; LL.append(f)
        done = conv or len(LL) >= max_iter
        if verbose: print(len(LL), round(f, 1), flush=True)
        if save_cb: save_cb(P, LL, done)
        if budget and time.time() - t0 > budget: break
    return P, LL, done



# ------------------------------------------------------------------ building a model
def spec_from(parents_next, latent_next, trans_obs, K=None, first_latent=None, trt_latent=False):
    """Assemble the family list. parents_next: {state column: observed parents at windows after the first};
    latent_next: {state column: is H a parent}; trans_obs: parents of H_t+1 besides H_t, e.g. [(8, 1), (9, 1)]."""
    S = []
    for c in STATE_COLS:
        S.append(fam(f"x{c}_first", c, "first", [], True if first_latent is None else first_latent.get(c, True), "state"))
        S.append(fam(f"x{c}_next", c, "next", parents_next[c], latent_next.get(c, True), "state"))
    for rows in ("first", "next"):
        S.append(fam(f"IV_{rows}", 8, rows, [(1, 0), (7, 0)], trt_latent, "treat", "IV"))
        S.append(fam(f"VP_{rows}", 9, rows, [(0, 0), (1, 0)], trt_latent, "treat", "VP"))
        S.append(fam(f"B_{rows}", 12, rows, [], False, "base", "B"))
    S.append(fam("H_first", "H", "first", [(12, 0)], None, "latent"))
    S.append(fam("H_next", "H", "next", trans_obs, None, "latent"))
    return S

# ------------------------------------------------------------------ the conference model's structure
# Inter-slice links of the REVEAL structure learned in the conference paper [23, 24] and used as the Stage 1 start
# and as the parent sets of the transition-counting baseline (Table 3). Rows: AL, MAP, PF, SC, PC, GCS, TB, CFB, IV,
# VP at window t; columns: AL, MAP, PF, SC, PC, GCS, TB, CFB at window t+1.
G_EMBC = np.array([[1, 0, 0, 0, 1, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0, 0],
                   [0, 0, 0, 0, 1, 0, 1, 0], [1, 0, 1, 0, 0, 1, 0, 0], [0, 0, 0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 1, 0, 0, 1],
                   [0, 1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 1, 0, 0, 0, 0]])


def embc_parents():
    """{state column: [(parent column, lag 1), ...]} of the conference structure; SOFA follows its own level."""
    out = {c: [(int(i), 1) for i in np.where(G_EMBC[:, c])[0]] for c in range(8)}
    out[10] = [(10, 1)]
    return out
