"""Impute missing values with the published procedure of the AI Clinician pipeline."""

# Part of the CareVue cohort build (Section 2.1). Run from a checkout of https://github.com/microsoft/mimic_sepsis
# at commit fce1d05, with this file copied into it. See cohorts/README.md for the order of the steps.
#!/usr/bin/env python
import argparse
import sys

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer


def fix_gaps_series(s: pd.Series) -> pd.Series:
    if s.notna().sum() == 0:
        return s
    s = s.astype(float).copy()
    s = s.interpolate(method="linear", limit_direction="both")
    return s


def per_trajectory_fix_gaps(df: pd.DataFrame, id_col: str, time_col: str, cols: list) -> pd.DataFrame:
    df = df.sort_values([id_col, time_col]).copy()

    def _apply(group: pd.DataFrame) -> pd.DataFrame:
        for c in cols:
            if c in group.columns:
                group[c] = fix_gaps_series(group[c])
        return group

    df = df.groupby(id_col, group_keys=False).apply(_apply)
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="mimic_iii_carevue_dataset_table.csv")
    parser.add_argument("--output", type=str, default="mimic_iii_carevue_dataset_table_imputed.csv")
    parser.add_argument("--neighbors", type=int, default=10)
    args = parser.parse_args()

    print(f"Loading {args.input} ...")
    df = pd.read_csv(args.input)

    required_cols = [
        "bloc","icustayid","mortality_90d","SOFA","Arterial_lactate","MeanBP",
        "PaO2_FiO2","Creatinine","Platelets_count","input_4hourly","max_dose_vaso",
        "age","CI","gender","GCS","SysBP","RR","bilirubin","balance"
    ]

    missing_required = [c for c in required_cols if c not in df.columns]
    if missing_required:
        print("ERROR: The following required columns are missing from the input:")
        for c in missing_required:
            print("   -", c)
        sys.exit(1)

    timevarying_cols = [
        "SOFA","Arterial_lactate","MeanBP","PaO2_FiO2","Creatinine",
        "Platelets_count","input_4hourly","max_dose_vaso","GCS",
        "SysBP","RR","bilirubin","balance"
    ]

    print("Applying per-trajectory interpolation (fixgaps) ...")
    df = per_trajectory_fix_gaps(df=df, id_col="icustayid", time_col="bloc", cols=timevarying_cols)

    print("Missingness after fixgaps (selected columns):")
    print(df[timevarying_cols].isna().mean())

    print("\nRunning KNN imputation on time-varying continuous features ...")
    imputer = KNNImputer(n_neighbors=args.neighbors, weights="distance", metric="nan_euclidean")
    knn_imputed = imputer.fit_transform(df[timevarying_cols].values)
    df[timevarying_cols] = knn_imputed

    if df["age"].isna().any():
        median_age = df["age"].median()
        print(f"Filling {df['age'].isna().sum()} missing ages with median={median_age:.1f}")
        df["age"] = df["age"].fillna(median_age)

    if df["CI"].isna().any():
        median_ci = df["CI"].median()
        print(f"Filling {df['CI'].isna().sum()} missing CI with median={median_ci:.1f}")
        df["CI"] = df["CI"].fillna(median_ci)

    if df["gender"].isna().any():
        mode_gender = df["gender"].mode().iloc[0]
        print(f"Filling {df['gender'].isna().sum()} missing gender with mode={mode_gender}")
        df["gender"] = df["gender"].fillna(mode_gender)
    df["gender"] = df["gender"].round().astype(int)

    if df["mortality_90d"].isna().any():
        print(f"Filling {df['mortality_90d'].isna().sum()} missing mortality_90d with 0.")
        df["mortality_90d"] = df["mortality_90d"].fillna(0)
    df["mortality_90d"] = df["mortality_90d"].round().clip(0, 1).astype(int)

    sofa_before_nan = df["SOFA"].isna().sum()
    if sofa_before_nan > 0:
        print(f"WARNING: SOFA still has {sofa_before_nan} NaNs before rounding; these should have been handled by KNN.")
    df["SOFA"] = df["SOFA"].round().clip(lower=0, upper=24).astype(int)

    print("\nFinal missingness (core columns):")
    print(df[required_cols].isna().mean())

    if df[required_cols].isna().any().any():
        print("\nWARNING: Some required columns still have NaNs after imputation.")

    print(f"\nSaving imputed dataset to {args.output} ...")
    df.to_csv(args.output, index=False)
    print("Done.")


if __name__ == "__main__":
    main()
