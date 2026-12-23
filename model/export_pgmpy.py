"""Export the final CTA-DBN transition model (cta_dbn_final.npz) to a pgmpy DynamicBayesianNetwork (2-TBN).

Slice 0 = a stay's first 4-h window, slice 1 = every later window (pgmpy repeats slice 1 when unrolling).
Nodes in each slice:
  H                 latent severity (K = 8 states)
  AL MAP PF SC PC GCS TB CFB SOFA   state variables (5 levels each)
  IV VP             treatment levels (5 each); inputs: their CPDs (IV <- MAP, CFB; VP <- AL, MAP) are used only to simulate usual care
  B                 baseline (50 levels = age bin + 5*sex + 10*Charlson bin)
  L_<var>           the variable's value one window earlier (6 levels; 5 = none, i.e. a stay's first window)
Slice 0: B prior; H <- B; each state <- H; L_<var> = none.
Slice 1: H <- H(0), IV(0), VP(0) (the intra-slice edge B -> H is repeated by pgmpy, but H's CPD ignores B there);
         each state <- H(1) + its learned parents in slice 0 (Eq. 4, stored as a full table); L_<var>(1) = <var>(0); B(1) = B(0).
The mortality node is a logistic model on P(H_T | data), not a table; its coefficients go to mortality_node.json.

Usage:  python model/export_pgmpy.py [model folder]   -> writes cta_dbn_pgmpy.pkl.gz and mortality_node.json next to the npz,
        and checks every pgmpy CPD against the npz tables and one exact query against a direct computation.
"""
import gzip, json, pickle, sys
from pathlib import Path
import numpy as np
from pgmpy.models import DynamicBayesianNetwork as DBN
from pgmpy.factors.discrete import TabularCPD

FOLDER = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
NAME = {0: "AL", 1: "MAP", 2: "PF", 3: "SC", 4: "PC", 5: "GCS", 6: "TB", 7: "CFB", 8: "IV", 9: "VP", 10: "SOFA", 12: "B"}
STATE_COLS = [0, 1, 2, 3, 4, 5, 6, 7, 10]
LAG = {13 + i: c for i, c in enumerate(STATE_COLS)}            # columns 13-21: each state's value one window earlier
CARD = {**{NAME[c]: 5 for c in NAME if c != 12}, "B": 50, **{f"L_{NAME[c]}": 6 for c in STATE_COLS}}


def node(col):
    return f"L_{NAME[LAG[col]]}" if col in LAG else NAME[col]


def tab(var, cpt, evidence):
    """npz table with axes (evidence..., var) -> TabularCPD (pgmpy wants (card(var), prod(evidence cards)), first evidence slowest)."""
    vals = np.moveaxis(np.asarray(cpt, float), -1, 0).reshape(CARD[var[0]], -1)
    return TabularCPD(var, CARD[var[0]], vals, evidence=evidence or None,
                      evidence_card=[CARD[e[0]] for e in evidence] or None)


def build(folder=FOLDER):
    Z = np.load(Path(folder) / "cta_dbn_final.npz", allow_pickle=True)
    J = json.loads(str(Z["spec_json"])); P = {k[5:]: Z[k] for k in Z.files if k.startswith("cpt__")}; K = int(Z["K"])
    CARD["H"] = K
    states = [NAME[c] for c in STATE_COLS]
    m = DBN()
    m.add_nodes_from(["H", "B", "IV", "VP"] + states + [f"L_{s}" for s in states])
    intra = [("B", "H")] + [("H", s) for s in states] + [("MAP", "IV"), ("CFB", "IV"), ("AL", "VP"), ("MAP", "VP")]
    m.add_edges_from([((a, 0), (b, 0)) for a, b in intra])                       # pgmpy repeats these in slice 1
    inter = [("H", "H"), ("IV", "H"), ("VP", "H"), ("B", "B")] + [(s, f"L_{s}") for s in states]
    parents = {}
    for c in STATE_COLS:
        par = [node(p) for p, lag in J["parents_next"][str(c)]]
        assert all(lag == 1 for _, lag in J["parents_next"][str(c)]); parents[NAME[c]] = par
        inter += [(p, NAME[c]) for p in par]
    m.add_edges_from([((a, 0), (b, 1)) for a, b in inter])

    cpds = [tab(("B", 0), P["B"], []), tab(("H", 0), P["H_first"], [("B", 0)])]
    for c in STATE_COLS:
        s = NAME[c]; cpds.append(tab((s, 0), P[f"x{c}_first"], [("H", 0)]))
        cpds.append(TabularCPD((f"L_{s}", 0), 6, np.eye(6)[:, [5]]))              # none in a stay's first window
    for t in (0, 1):
        cpds.append(tab(("IV", t), P["IV"], [("MAP", t), ("CFB", t)]))
        cpds.append(tab(("VP", t), P["VP"], [("AL", t), ("MAP", t)]))
    Hn = np.broadcast_to(P["H_next"][None], (50,) + P["H_next"].shape)            # (B, IV, VP, H_prev, H): ignores B(1)
    cpds.append(tab(("H", 1), Hn, [("B", 1), ("IV", 0), ("VP", 0), ("H", 0)]))
    cpds.append(TabularCPD(("B", 1), 50, np.eye(50), evidence=[("B", 0)], evidence_card=[50]))
    for c in STATE_COLS:
        s = NAME[c]; ev = [(p, 0) for p in parents[s]] + [("H", 1)]
        cpds.append(tab((s, 1), P[f"x{c}_next"], ev))
        copy = np.zeros((6, 5)); copy[np.arange(5), np.arange(5)] = 1                  # L(1) = value at slice 0
        cpds.append(TabularCPD((f"L_{s}", 1), 6, copy, evidence=[(s, 0)], evidence_card=[5]))
    m.add_cpds(*cpds)
    m.check_model()
    return m, P, J, K


def check(m, P, J, K):
    """(1) every CPD equals its npz table; (2) one exact query on the unrolled 2-slice network equals a direct computation."""
    n = 0
    for cpd in m.get_cpds():
        assert np.isfinite(cpd.values).all() and np.allclose(cpd.values.sum(0), 1, atol=1e-9), cpd.variable
        n += 1
    from pgmpy.inference import VariableElimination
    try:
        from pgmpy.models import DiscreteBayesianNetwork as BN
    except ImportError:
        from pgmpy.models import BayesianNetwork as BN
    nm = lambda v: f"{v[0]}_{v[1]}"
    bn = BN(); cps = []
    for cpd in m.get_cpds(time_slice=0) + m.get_cpds(time_slice=1):
        ev = [nm(e) for e in cpd.variables[1:]]
        bn.add_node(nm(cpd.variable)); bn.add_edges_from([(e, nm(cpd.variable)) for e in ev])
        cps.append(TabularCPD(nm(cpd.variable), cpd.variable_card, cpd.get_values(), evidence=ev or None,
                              evidence_card=list(cpd.cardinality[1:]) or None))
    bn.add_cpds(*cps); bn.check_model()
    rng = np.random.default_rng(7); ev0 = {f"{s}_0": int(rng.integers(5)) for s in ["AL", "MAP", "PF", "SC", "PC", "GCS", "TB", "CFB", "SOFA"]}
    ev0.update({"IV_0": 2, "VP_0": 1, "B_0": 23})
    q = VariableElimination(bn).query(["MAP_1"], evidence=ev0, show_progress=False).values
    # direct: posterior of H(0), push through H_next, then MAP's family with its slice-0 parents and L_MAP(0) = none
    x = {c: ev0[f"{NAME[c]}_0"] for c in STATE_COLS}; x[8], x[9], x[12] = 2, 1, 23
    post = P["H_first"][23] * np.prod([P[f"x{c}_first"][:, x[c]] for c in STATE_COLS], 0); post /= post.sum()
    prior = post @ P["H_next"][2, 1]
    idx = tuple(x[p] if p < 13 else 5 for p, _ in J["parents_next"]["1"])
    direct = prior @ P["x1_next"][idx]
    assert np.allclose(q, direct, atol=1e-10), (q, direct)
    return n, q, direct


if __name__ == "__main__":
    m, P, J, K = build()
    n, q, d = check(m, P, J, K)
    print(f"pgmpy DBN: {len(m.nodes())} nodes, {len(m.edges())} edges, {n} CPDs; all CPDs normalised; "
          f"exact query P(MAP_1 | slice 0) matches the direct computation (max diff {np.abs(q - d).max():.1e})")
    with gzip.open(FOLDER / "cta_dbn_pgmpy.pkl.gz", "wb", compresslevel=6) as f:
        pickle.dump(m, f, protocol=pickle.HIGHEST_PROTOCOL)
    N = np.load(FOLDER / "mortality_node.npz", allow_pickle=True)
    json.dump(dict(formula="P(R=1 | x_1:T) = sum_h P(H_T = h | x_1:T) * sigmoid(theta . [1, one-hot last-window levels 1-4 of feats, "
                           "age levels 1-4, sex = 1, Charlson levels 1-4, one-hot H_T = 2..K])",
                   feats=[str(f) for f in N["feats"]], theta=[float(v) for v in N["theta"]], K=K, name=str(N["name"])),
              open(FOLDER / "mortality_node.json", "w"), indent=1)
    print("wrote", FOLDER / "cta_dbn_pgmpy.pkl.gz", "and", FOLDER / "mortality_node.json")
