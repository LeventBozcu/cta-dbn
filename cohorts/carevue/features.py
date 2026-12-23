"""Keep the variables the model uses and give them the column names the rest of the pipeline expects."""

# Part of the CareVue cohort build (Section 2.1). Run from a checkout of https://github.com/microsoft/mimic_sepsis
# at commit fce1d05, with this file copied into it. See cohorts/README.md for the order of the steps.
import pandas as pd
import numpy as np

IN_PATH  = "sepsis_final_data_RAW_withTimes_carevue_cci_morta90.csv"
OUT_PATH = "mimic_iii_carevue_dataset_table.csv"

print(f"Loading {IN_PATH} ...")
df = pd.read_csv(IN_PATH)

if "step" not in df.columns:
    raise ValueError("Input file has no 'step' column.")
df["step"] = df["step"] + 1

if "o:age" not in df.columns:
    raise ValueError("Input file has no 'o:age' column.")
df["o:age"] = np.floor(df["o:age"] / 365.25)

rename_map = {
    "step":                        "bloc",
    "m:icustayid":                 "icustayid",
    "o:morta_90":                  "mortality_90d",
    "o:SOFA":                      "SOFA",
    "o:Arterial_lactate":          "Arterial_lactate",
    "o:MeanBP":                    "MeanBP",
    "o:PaO2_FiO2":                 "PaO2_FiO2",
    "o:Creatinine":                "Creatinine",
    "o:Platelets_count":           "Platelets_count",
    "o:input_4hourly":             "input_4hourly",
    "o:max_dose_vaso":             "max_dose_vaso",
    "o:age":                       "age",
    "o:charlson_comorbidity_index":"CI",
    "o:gender":                    "gender",
    "o:GCS":                       "GCS",
    "o:SysBP":                     "SysBP",
    "o:RR":                        "RR",
    "o:Total_bili":                "bilirubin",
    "o:cumulated_balance":         "balance",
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

print(f"Saving core-feature CareVue file to {OUT_PATH} ...")
df.to_csv(OUT_PATH, index=False)
print("Done.")
