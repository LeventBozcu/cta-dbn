"""Compare the pgmpy export with the NumPy package on real external stays.

Next-window distribution of every state variable at each stay's second window, pgmpy exact inference against
ctadbn.fitted.one_step. Prints the largest difference only.

  python model/check_pgmpy_vs_package.py [modelling file]
"""
import sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import export_pgmpy as ex
from ctadbn import fitted as fm
from ctadbn.data import MODELLING
from pgmpy.inference import VariableElimination
M = fm.load(); df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else MODELLING["carevue"])
D, T = fm.prepare(df); alpha, prior = fm.filter_posterior(M, D); pred = fm.one_step(M, D, alpha, prior)
m, P, J, K = ex.build(Path(__file__).resolve().parent); 
from pgmpy.factors.discrete import TabularCPD
try:
    from pgmpy.models import DiscreteBayesianNetwork as BN
except ImportError:
    from pgmpy.models import BayesianNetwork as BN
nm = lambda v: f"{v[0]}_{v[1]}"; bn = BN(); cps = []
for cpd in m.get_cpds(time_slice=0) + m.get_cpds(time_slice=1):
    ev = [nm(e) for e in cpd.variables[1:]]; bn.add_node(nm(cpd.variable)); bn.add_edges_from([(e, nm(cpd.variable)) for e in ev])
    cps.append(TabularCPD(nm(cpd.variable), cpd.variable_card, cpd.get_values(), evidence=ev or None, evidence_card=list(cpd.cardinality[1:]) or None))
bn.add_cpds(*cps); ve = VariableElimination(bn)
names = ["AL", "MAP", "PF", "SC", "PC", "GCS", "TB", "CFB", "SOFA"]; cols = [0, 1, 2, 3, 4, 5, 6, 7, 10]
rng = np.random.default_rng(3); starts = [s for s in D["start"] if D["L"][D["seg"][s]] >= 2]; pick = rng.choice(starts, 20, replace=False)
worst = 0.0
for s in pick:
    v = D["V"][s]; ev = {f"{n}_0": int(v[c]) for n, c in zip(names, cols)}; ev.update({"IV_0": int(v[8]), "VP_0": int(v[9]), "B_0": int(v[12])})
    for j, n in enumerate(names):
        q = ve.query([f"{n}_1"], evidence=ev, show_progress=False).values
        worst = max(worst, float(np.abs(q - pred[s + 1, j]).max()))
print(f"20 CareVue stays x 9 variables: largest difference between pgmpy and the package = {worst:.2e}")
