"""One standard SOFA score for both cohorts (Section 2.1, Supplementary Section S1.1).

The two pipelines compute SOFA differently, so it is recomputed here from the per-window values the model sees,
following Vincent et al. 1996 and mimic-code's sofa.sql, with a norepinephrine-equivalent vasopressor dose:
  respiration  PaO2/FiO2 < 400: 1, < 300: 2, < 200 with mechanical ventilation: 3, < 100 with ventilation: 4
  coagulation  platelets < 150: 1, < 100: 2, < 50: 3, < 20: 4
  liver        bilirubin >= 1.2: 1, >= 2: 2, >= 6: 3, >= 12: 4
  cardiovasc.  MAP < 70: 1, any vasopressor: 3, vasopressor > 0.1 ug/kg/min: 4
  CNS          GCS 13-14: 1, 10-12: 2, 6-9: 3, < 6: 4
  renal        the larger of creatinine >= 1.2: 1, >= 2: 2, >= 3.5: 3, >= 5: 4 and urine output < 500 mL/day: 3,
               < 200 mL/day: 4, the daily rate taken over the last six windows that recorded any urine (at least three
               of six); a window with exactly 0 mL counts as not recorded
The score is then cut at 2, 4, 6 and 10, the levels of Table 2. The file also carries the in-hospital death label.

Input:  the cohort files, cache/modelling_*_base.csv, the two severity-score exports
Output: cache/modelling_*_sofa.csv and results/sofa_*.csv

  python -m cohorts.standard_sofa
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from ctadbn.paths import CACHE, DATA, RESULTS

R, OUT, C = DATA, RESULTS, CACHE
SRT = lambda T: T.sort_values(["icustayid", "bloc"], kind="mergesort").reset_index(drop=True)

def components(pf, vent, pl, bi, mp, vp, gcs, cr, uo_daily=None):
    return pd.DataFrame({
        "resp": np.select([(pf < 100) & vent, (pf < 200) & vent, pf < 300, pf < 400], [4, 3, 2, 1], 0),
        "coag": np.select([pl < 20, pl < 50, pl < 100, pl < 150], [4, 3, 2, 1], 0),
        "liver": np.select([bi >= 12, bi >= 6, bi >= 2, bi >= 1.2], [4, 3, 2, 1], 0),
        "cardio": np.select([vp > 0.1, vp > 0, mp < 70], [4, 3, 1], 0),
        "cns": np.select([gcs < 6, gcs < 10, gcs < 13, gcs < 15], [4, 3, 2, 1], 0),
        "renal": np.maximum(np.select([cr >= 5, cr >= 3.5, cr >= 2, cr >= 1.2], [4, 3, 2, 1], 0),
                            0 if uo_daily is None else np.select([uo_daily < 200, uo_daily < 500], [4, 3], 0))})

def uo_daily(M):
    rec = M.uo.to_numpy(float) > 0; g = M.assign(rec=rec, u=np.where(rec, M.uo.to_numpy(float), 0.0)).groupby("icustayid")
    n6 = g.rec.transform(lambda s: s.rolling(6, min_periods=1).sum()).to_numpy(); u6 = g.u.transform(lambda s: s.rolling(6, min_periods=1).sum()).to_numpy()
    return np.where(n6 >= 3, u6 / np.maximum(n6, 1) * 6, np.nan)

def b7_rule(r):
    pf, pl, bi, mp, vp, gcs, cr = (r[c].to_numpy(float) for c in ("PaO2_FiO2", "Platelets_count", "bilirubin", "MeanBP", "max_dose_vaso", "GCS", "Creatinine"))
    return (np.select([pf < 100, pf < 200, pf < 300, pf < 400], [4, 3, 2, 1], 0) + np.select([pl < 20, pl < 50, pl < 100, pl < 150], [4, 3, 2, 1], 0)
            + np.select([bi >= 12, bi >= 6, bi >= 2, bi >= 1.2], [4, 3, 2, 1], 0) + np.select([vp > 0.1, vp > 0, mp < 70], [4, 3, 1], 0)
            + np.select([gcs < 6, gcs < 10, gcs < 13, gcs < 15], [4, 3, 2, 1], 0) + np.select([cr >= 5, cr >= 3.5, cr >= 2, cr >= 1.2], [4, 3, 2, 1], 0))

def binned(total): return np.digitize(total, [2, 4, 6, 10])

vent = {"iv": pd.read_csv(R / "patient_timeseries_v4.csv", usecols=["stay_id", "timestep", "mechvent", "uo_step"]).rename(columns={"stay_id": "icustayid", "timestep": "bloc", "uo_step": "uo"}),
        "cv": pd.read_csv(R / "carevue_raw_with_times.csv", usecols=["m:icustayid", "step", "o:mechvent", "o:output_4hourly"]).rename(
            columns={"m:icustayid": "icustayid", "step": "bloc", "o:mechvent": "mechvent", "o:output_4hourly": "uo"})}        # CareVue final file: bloc = source step
LAB = {"iv90": pd.read_csv(R / "patient_timeseries_v4.csv", usecols=["stay_id", "morta_90"]).groupby("stay_id").morta_90.first(),
       "iv": pd.read_csv(R / "severity_scores_mimic_iv.csv").set_index("stay_id").hosp_mort,
       "cv": pd.read_csv(R / "severity_scores_carevue.csv").set_index("icustay_id").hosp_mort}
rows, comp_rows, auc_rows = [], [], []
for coh, f in (("iv", "mimic_iv"), ("cv", "carevue")):
    Rw = SRT(pd.read_csv(R / f"cohort_{f}.csv")); S = SRT(pd.read_csv(C / f"modelling_{f}_base.csv"))
    assert (S.icustayid.values == Rw.icustayid.values).all() and (S.bloc.values == Rw.bloc.values).all()
    v = vent[coh].astype({"icustayid": "int64"}); M = Rw.merge(v, on=["icustayid", "bloc"], how="left"); assert len(M) == len(Rw) and M.mechvent.notna().all()
    K = components(M.PaO2_FiO2.to_numpy(float), M.mechvent.to_numpy() > 0, M.Platelets_count.to_numpy(float), M.bilirubin.to_numpy(float),
                   M.MeanBP.to_numpy(float), M.max_dose_vaso.to_numpy(float), M.GCS.to_numpy(float), M.Creatinine.to_numpy(float), uo_daily(M))
    new = K.sum(1).to_numpy(); old = Rw.SOFA.to_numpy(float); b7 = b7_rule(Rw)
    assert (binned(old) == S.SOFA.to_numpy()).all(), "paper SOFA bins are not edges 2/4/6/10 of the SOFA column"
    for nm, x in (("pipeline (paper)", old), ("b7 rule", b7), ("standard (new)", new)):
        d = np.bincount(binned(x), minlength=5) / len(x)
        rows.append({"cohort": coh, "SOFA": nm, "mean": x.mean(), "median": np.median(x), "p90": np.percentile(x, 90), **{f"bin{k}": d[k] for k in range(5)},
                     "bin agreement with new": float(np.mean(binned(x) == binned(new)))})
        st = pd.DataFrame({"id": Rw.icustayid, "s": x, "y": Rw.mortality_90d, "b": Rw.bloc})
        mx, fw = st.groupby("id").agg(s=("s", "max"), y=("y", "first")), st.sort_values("b").groupby("id").first()
        auc_rows.append({"cohort": coh, "SOFA": nm, "AUROC max over stay": roc_auc_score(mx.y, mx.s), "AUROC first window": roc_auc_score(fw.y, fw.s)})
    comp_rows.append({"cohort": coh, "ventilated windows": float(np.mean(M.mechvent > 0)), "urine rate available": float(np.mean(~np.isnan(uo_daily(M)))), **{k: float(K[k].mean()) for k in K}})
    S2 = S.copy(); S2["SOFA"] = binned(new)
    # outcome labels: 'mortality_90d' was in-hospital mortality in the MIMIC-IV files (morta_hosp); replace by true 90-day mortality,
    # and add hospital_expire_flag (the outcome model's label, from the severity-score exports) to both cohorts
    if coh == "iv": S2["mortality_90d"] = S2.icustayid.map(LAB["iv90"]).astype(int)
    S2["hosp_mort"] = S2.icustayid.map(LAB[coh])
    S2.to_csv(C / f"modelling_{f}_sofa.csv", index=False)
    print(coh, "written", len(S2), "rows; bins changed vs paper", f"{np.mean(S2.SOFA != S.SOFA):.3f}", "vs b7 'sofa' variant", f"{np.mean(binned(b7) != S2.SOFA):.3f}")
pd.set_option("display.width", 250)
for nm, T in (("distribution", rows), ("mean sub-scores (new)", comp_rows), ("mortality discrimination", auc_rows)):
    D = pd.DataFrame(T); D.to_csv(OUT / f"sofa_{nm.split()[0]}.csv", index=False); print("\n" + nm); print(D.round(3).to_string(index=False))
