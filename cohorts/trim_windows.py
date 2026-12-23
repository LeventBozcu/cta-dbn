"""Keep the 4-hour windows each cohort contributes and number them from 1 (Section 2.1).

MIMIC-IV keeps windows 1-19. CareVue keeps windows 2-20 and renumbers them 1-19: its pipeline starts 28 hours
before onset, four hours earlier than MIMIC-IV, so its first window is dropped. Stays left without a window are
dropped, which is where the 136 CareVue stays of Table S1 go.

Input:  data/mimic_iv_table.csv, data/carevue_table_imputed.csv
Output: data/cohort_mimic_iv.csv (35,186 stays), data/cohort_carevue.csv (5,129 stays)

A MATLAB version of this step is kept in cohorts/matlab/create_learning_datasets.m; the two agree row for row.

  python -m cohorts.trim_windows
"""
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"


def trim(table, first, last, shift):
    T = pd.read_csv(table).sort_values(["icustayid", "bloc"], kind="mergesort")
    T = T[(T.bloc >= first) & (T.bloc <= last)].copy()
    T["bloc"] = T.bloc - shift
    return T.reset_index(drop=True)


if __name__ == "__main__":
    for name, table, first, last, shift in (("mimic_iv", "mimic_iv_table.csv", 1, 19, 0),
                                            ("carevue", "carevue_table_imputed.csv", 2, 20, 1)):
        T = trim(DATA / table, first, last, shift)
        T.to_csv(DATA / f"cohort_{name}.csv", index=False)
        print(f"{name}: {T.icustayid.nunique():,} stays, {len(T):,} windows, bloc {T.bloc.min()}-{T.bloc.max()}")
