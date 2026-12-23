"""Why 4,018 CareVue stays with suspected infection have no charted data in the extraction window (Table S1).

The cohort code applies its age filter inside the same loop as the charted-data check, so that one line of Table S1
mixes two reasons. This splits them: patients under 18, and adults whose infection onset falls outside their ICU
stay, so that no record of theirs lies in the window.

    CTADBN_CAREVUE_FILES=/path/to/processed_files_carevue python -m cohorts.carevue.flow_without_data
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import os

import numpy as np
import pandas as pd

from ctadbn.paths import RESULTS

D = os.environ["CTADBN_CAREVUE_FILES"]
rd = lambda f, **k: pd.read_csv(os.path.join(D, f), sep="|", **k)
dem = rd("demog.csv").drop_duplicates(subset=["admittime", "dischtime"], keep="first")
abx = rd("abx.csv"); cul = rd("culture.csv"); mic = rd("microbio.csv")
mic["charttime"] = mic["charttime"].fillna(mic["chartdate"]); mic = mic.drop(columns=["chartdate"])
bac = pd.concat([mic, cul], sort=False, ignore_index=True)
dm = dem.reset_index(drop=True).assign(order=lambda x: np.arange(len(x)))
H48 = 48 * 3600
def fill(ev, tcol, key):
    """the code's fill-in rule: among the ICU stays matched on `key`, the last one whose [intime - 48 h, outtime + 48 h]
    contains the event; if only one stay matches, that one whatever the time."""
    na = ev.index[ev.icustay_id.isna()]
    m = ev.loc[na, [tcol] + key].reset_index().merge(dm[key + ["icustay_id", "intime", "outtime", "order"]], on=key, how="inner")
    n = m.groupby("index").icustay_id.transform("size")
    ok = ((m[tcol] >= m.intime - H48) & (m[tcol] <= m.outtime + H48)) | (n == 1)
    pick = m[ok].sort_values("order").groupby("index").icustay_id.last()
    ev.loc[pick.index, "icustay_id"] = pick.values
    return len(na), len(pick)
print("bacterio fill 1 (subject, time):", fill(bac, "charttime", ["subject_id"]))
na = bac.index[bac.icustay_id.isna()]
m = bac.loc[na, ["subject_id", "hadm_id"]].reset_index().merge(dm[["subject_id", "hadm_id", "icustay_id"]], on=["subject_id", "hadm_id"])
one = m.groupby("index").icustay_id.agg(["size", "first"]); one = one[one["size"] == 1]
bac.loc[one.index, "icustay_id"] = one["first"].values; print("bacterio fill 2 (subject + admission, single stay):", len(na), len(one))
print("abx fill (admission, time):", fill(abx, "startdate", ["hadm_id"]))
AB = abx.dropna(subset=["icustay_id"]).groupby("icustay_id").startdate.apply(lambda s: s.values)
BA = bac.dropna(subset=["icustay_id"]).groupby("icustay_id").charttime.apply(lambda s: s.values)
onset = {}
for i in dem.icustay_id.values:
    if i not in AB.index or i not in BA.index: continue
    ab, ba = AB[i], BA[i]
    Dm = np.abs(ab[:, None] - ba[None, :]) / 3600
    for r in range(len(ab)):
        I = np.argmin(Dm[r]); M = Dm[r, I]
        if M <= 24 and ab[r] <= ba[I]: onset[i] = ab[r]; break
        if M <= 72 and ab[r] >= ba[I]: onset[i] = ba[I]; break
on = pd.Series(onset); d = dem.set_index("icustay_id").loc[on.index]
adult = d.age > 6574
print("onset stays", len(on), "under 18", int((~adult).sum()), "adults", int(adult.sum()), flush=True)
A = on[adult.values]; lo, hi = A - 29 * 3600, A + 53 * 3600
has = pd.Series(False, index=A.index)
files = [f for f in sorted(os.listdir(D)) if f.startswith("ce")] + ["labs_ce.csv", "labs_le.csv", "mechvent.csv"]
for f in files:
    tc = "timestp" if f == "labs_le.csv" else "charttime"
    for c in rd(f, usecols=["icustay_id", tc], chunksize=4_000_000):
        c = c[c.icustay_id.isin(A.index)]
        ok = (c[tc] >= c.icustay_id.map(lo)) & (c[tc] <= c.icustay_id.map(hi))
        has.loc[np.unique(c.icustay_id[ok])] = True
    print(" scanned", f, int(has.sum()), flush=True)
nod = A.index[~has.values]; dn = d.loc[nod]; o = A.loc[nod]
pos = np.select([o + 53 * 3600 < dn.intime, o - 29 * 3600 > dn.outtime], ["window ends before ICU admission (onset > 53 h before admission)", "window starts after ICU discharge (onset > 29 h after discharge)"], "window overlaps the ICU stay but holds no record")
rows = [("Suspected infection (recomputed)", len(on)), ("  under 18 (excluded by the age filter in the same step)", int((~adult).sum())),
        ("  adults", int(adult.sum())), ("  adults with charted data in onset -29 h to +53 h", int(has.sum())), ("  adults without charted data", len(nod))]
rows += [(f"    {k}", int(v)) for k, v in pd.Series(pos).value_counts().items()]
age_days = d.age[~adult]
rows += [("  under-18 stays with age < 1 year (neonates)", int((age_days < 365).sum()))]
R = pd.DataFrame(rows, columns=["step", "stays"]); R.to_csv(RESULTS / "flow_carevue_nodata.csv", index=False)
print(R.to_string(index=False))
