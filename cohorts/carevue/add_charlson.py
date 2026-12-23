"""Add the Charlson comorbidity index of each stay to the cohort file."""

# Part of the CareVue cohort build (Section 2.1). Run from a checkout of https://github.com/microsoft/mimic_sepsis
# at commit fce1d05, with this file copied into it. See cohorts/README.md for the order of the steps.
import os
import pandas as pd

# === 1. Paths ===
PTS_PATH   = "sepsis_final_data_RAW_withTimes_carevue.csv"                 # RAW CareVue sepsis cohort
DEMOG_PATH = os.path.join("processed_files_carevue", "demog.csv")         # from preprocess_cci.py (sep='|')
OUT_PATH   = "sepsis_final_data_RAW_withTimes_carevue_cci.csv"            # new RAW file with CCI added

print("Loading RAW CareVue sepsis cohort ...")
pts = pd.read_csv(PTS_PATH)

print("Loading demog.csv with Charlson ...")
demog = pd.read_csv(DEMOG_PATH, sep="|")

# --- sanity checks on demog ---
if "icustay_id" not in demog.columns:
    raise ValueError("demog.csv has no 'icustay_id' column. Check DEMOG_PATH or file contents.")

if "charlson_comorbidity_index" not in demog.columns:
    raise ValueError("demog.csv has no 'charlson_comorbidity_index' column. Did preprocess_cci.py run correctly?")

demog_cc = demog[["icustay_id", "charlson_comorbidity_index"]].drop_duplicates("icustay_id")

# === 2. Merge CCI onto RAW timeseries ===
if "m:icustayid" not in pts.columns:
    raise ValueError("sepsis_final_data_RAW_withTimes_carevue.csv has no 'm:icustayid' column.")

print("Merging Charlson onto RAW CareVue sepsis cohort ...")
merged = pts.merge(
    demog_cc,
    how="left",
    left_on="m:icustayid",
    right_on="icustay_id"
)

merged = merged.drop(columns=["icustay_id"])
merged = merged.rename(columns={
    "charlson_comorbidity_index": "o:charlson_comorbidity_index"
})

# === 3. Insert CCI after 'o:age' for readability ===
cols = list(merged.columns)
cci_col = "o:charlson_comorbidity_index"

if cci_col not in cols:
    raise RuntimeError("Charlson column missing after merge; aborting.")

if "o:age" not in cols:
    raise RuntimeError("'o:age' column not found in RAW file; cannot place CCI after age.")

cols.remove(cci_col)
age_idx = cols.index("o:age")
cols = cols[:age_idx + 1] + [cci_col] + cols[age_idx + 1:]
merged = merged[cols]

cc_per_stay = merged.groupby("m:icustayid")[cci_col].nunique()
if (cc_per_stay > 1).any():
    print("WARNING: some m:icustayid have >1 Charlson value. Check demog / join consistency.")

print(f"Saving new RAW CareVue file with CCI to {OUT_PATH} ...")
merged.to_csv(OUT_PATH, index=False)

print("Done. Use sepsis_final_data_RAW_withTimes_carevue_cci.csv as input to your next step.")
