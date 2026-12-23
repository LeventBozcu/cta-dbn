"""Export SAPS-II and OASIS and the in-hospital death flag of every stay (the reference scores of Table 4)."""

# Part of the CareVue cohort build (Section 2.1). Run from a checkout of https://github.com/microsoft/mimic_sepsis
# at commit fce1d05, with this file copied into it. See cohorts/README.md for the order of the steps.
import os
import getpass
import psycopg2
import pandas as pd

DB_NAME = "mimic_carevue"
DB_USER = "postgres"
DB_PASSWORD = os.environ.get("POSTGRES_PASSWORD", "")
DB_HOST = "localhost"
DB_PORT = 5432

MIMIC_SCHEMA = "mimiciii"
SCORE_SCHEMA = "public"   # change if your sapsii/oasis tables live elsewhere

OUT_CSV = "severity_scores_carevue.csv"

def main():
    password = DB_PASSWORD or getpass.getpass("PostgreSQL password: ")

    conn = psycopg2.connect(
        dbname=DB_NAME,
        user=DB_USER,
        password=password,
        host=DB_HOST,
        port=DB_PORT,
        options="-c search_path=public,mimiciii"
    )

    query = f'''
    SELECT
        s.icustay_id,
        s.sapsii,
        o.oasis,
        ad.hospital_expire_flag AS hosp_mort,
        CAST(EXTRACT(EPOCH FROM age(p.dod, ad.dischtime)) <= 24*3600 AS INT) AS morta_hosp2
    FROM {SCORE_SCHEMA}.sapsii s
    JOIN {SCORE_SCHEMA}.oasis o
        ON s.icustay_id = o.icustay_id
    JOIN {MIMIC_SCHEMA}.icustays i
        ON s.icustay_id = i.icustay_id
    JOIN {MIMIC_SCHEMA}.admissions ad
        ON i.hadm_id = ad.hadm_id
    JOIN {MIMIC_SCHEMA}.patients p
        ON p.subject_id = i.subject_id;
    '''

    print("Running SQL and loading into pandas ...")
    df = pd.read_sql_query(query, conn)

    if "morta_hosp2" in df.columns:
        df["morta_hosp2"] = df["morta_hosp2"].fillna(0).astype(int)

    if {"hosp_mort", "morta_hosp2"}.issubset(df.columns):
        mismatches = (df["hosp_mort"] != df["morta_hosp2"])
        n_mismatch = int(mismatches.sum())
        n_total = len(df)

        print("\n=== Comparison: hosp_mort vs morta_hosp2 ===")
        print(f"Total rows: {n_total}")
        print(f"Mismatches: {n_mismatch}")
        if n_mismatch > 0:
            print("\nContingency table (hosp_mort vs morta_hosp2):")
            print(pd.crosstab(df["hosp_mort"], df["morta_hosp2"],
                              rownames=["hosp_mort"], colnames=["morta_hosp2"]))

    print("\nResult head:")
    print(df.head())

    print(f"\nSaving to {OUT_CSV} ...")
    df.to_csv(OUT_CSV, index=False)

    conn.close()
    print("Done.")

if __name__ == "__main__":
    main()
