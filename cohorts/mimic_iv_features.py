"""Keep the variables the model uses from the MIMIC-sepsis output and rename them (Section 2.1).

Input:  patient_timeseries_v4.csv, written by the MIMIC-sepsis pipeline (see docs/reproduce.md).
Output: data/mimic_iv_table.csv, one row per ICU stay and 4-hour window.

  python -m cohorts.mimic_iv_features
"""
import pandas as pd

IN_PATH  = "data/patient_timeseries_v4.csv"
OUT_PATH = "data/mimic_iv_table.csv"

print(f"Loading {IN_PATH} ...")
df = pd.read_csv(IN_PATH)

rename_map = {
    "timestep":                  "bloc",
    "stay_id":                   "icustayid",
    "morta_hosp":                "mortality_90d",
    "sofa_score":                "SOFA",
    "lactate":                   "Arterial_lactate",
    "map":                       "MeanBP",
    "pf_ratio":                  "PaO2_FiO2",
    "creatinine":                "Creatinine",
    "platelets":                 "Platelets_count",
    "fluid_step":                "input_4hourly",
    "vaso_max":                  "max_dose_vaso",
    "age":                       "age",
    "charlson_comorbidity_index":"CI",
    "gender":                    "gender",
    "gcs":                       "GCS",
    "sbp_arterial":              "SysBP",
    "respiratory_rate":          "RR",
    "bilirubin_total":           "bilirubin",
    "balance":                   "balance"
}

missing = [c for c in rename_map if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns in {IN_PATH}: {missing}")

df = df.rename(columns=rename_map)

keep_cols = [
    "bloc","icustayid","mortality_90d","SOFA","Arterial_lactate","MeanBP",
    "PaO2_FiO2","Creatinine","Platelets_count","input_4hourly","max_dose_vaso",
    "age","CI","gender","GCS","SysBP","RR","bilirubin","balance"
]

df = df[keep_cols]

print(f"Saving core-feature MIMIC-IV file to {OUT_PATH} ...")
df.to_csv(OUT_PATH, index=False)
print("Done.")
