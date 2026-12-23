# The CareVue pipeline

These scripts build the external validation cohort on top of
[mimic_sepsis](https://github.com/microsoft/mimic_sepsis) (MIT license, Microsoft), the Python port of the AI Clinician
cohort, at commit `fce1d05`. Only our own additions and changes are here, so copy them into a checkout of that
repository and run them from there; `docs/reproduce.md` gives the order and what each one produces.

`preprocess.py`, `sepsis_cohort.py` and `participant_flow.py` are that project's files with our changes applied, and
they keep its MIT license header, which is also in `LICENSE-mimic_sepsis`. The rest are ours.

| Script | What it does |
|---|---|
| `preprocess.py` | exports the tables the cohort needs from a PostgreSQL copy of MIMIC-III, with the Charlson index added |
| `sepsis_cohort.py` | the sepsis cohort itself, 5,265 ICU stays |
| `add_charlson.py` | puts the Charlson index on the trajectories |
| `add_mortality.py` | puts the in-hospital death label on them |
| `features.py` | keeps and renames the variables the model uses |
| `impute.py`, `knn_imputer.py` | the pipeline's imputation of the per-window values |
| `severity_scores.py` | SAPS-II and OASIS, for the comparison of Table 4 |
| `participant_flow.py` | the CareVue counts of Table S1, from the database |
| `flow_without_data.py` | the same counts from the exported files alone, with no database |
