"""Add 90-day mortality to the cohort file."""

# Part of the CareVue cohort build (Section 2.1). Run from a checkout of https://github.com/microsoft/mimic_sepsis
# at commit fce1d05, with this file copied into it. See cohorts/README.md for the order of the steps.
import os
import pandas as pd

# === 1. Paths ===
PTS_PATH   = "sepsis_final_data_RAW_withTimes_carevue_cci.csv"             # current CareVue timeseries
DEMOG_PATH = os.path.join("processed_files_carevue", "demog.csv")         # from preprocess_cci.py (sep='|')
OUT_PATH   = "sepsis_final_data_RAW_withTimes_carevue_cci_morta90.csv"

print("Loading sepsis_final_data_RAW_withTimes_carevue_cci ...")
df = pd.read_csv(PTS_PATH)

print("Loading demog.csv (with morta_90) ...")
demog = pd.read_csv(DEMOG_PATH, sep="|")

# --- 2. Basic checks on required columns ---
if "icustay_id" not in demog.columns:
    raise ValueError("demog.csv has no 'icustay_id' column. Check DEMOG_PATH or file contents.")

if "morta_90" not in demog.columns:
    raise ValueError("demog.csv has no 'morta_90' column. Did preprocess_cci.py run correctly?")

if "m:icustayid" not in df.columns:
    raise ValueError("sepsis_final_data_RAW_withTimes_carevue_cci.csv has no 'm:icustayid' column.")

# --- 3. Reduce demog to (icustay_id, morta_90) and deduplicate ---
demog_m90 = demog[["icustay_id", "morta_90"]].drop_duplicates("icustay_id")

print("Merging morta_90 onto sepsis_final_data_RAW_withTimes_carevue_cci ...")
df = df.merge(
    demog_m90,
    how="left",
    left_on="m:icustayid",
    right_on="icustay_id"
)

df = df.drop(columns=["icustay_id"])
df = df.rename(columns={"morta_90": "o:morta_90"})
df["o:morta_90"] = df["o:morta_90"].fillna(0).astype(int)

cols = list(df.columns)
if "o:morta_90" in cols and "a:action" in cols:
    cols.remove("o:morta_90")
    insert_idx = cols.index("a:action")
    cols = cols[:insert_idx] + ["o:morta_90"] + cols[insert_idx:]
    df = df[cols]

print("Value counts for o:morta_90 after fill:")
print(df["o:morta_90"].value_counts(dropna=False))

print(f"Saving updated CareVue file to {OUT_PATH} ...")
df.to_csv(OUT_PATH, index=False)

print("Done.")
