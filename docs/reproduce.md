# Reproducing the results

Python 3.10 or later, `pip install -r requirements.txt`, and a PhysioNet credential for each database. Every command
is run from the repository root, so that the `ctadbn` package resolves without being installed.

Patient-level files are written to `cache/` and `data/`, which `.gitignore` keeps out of the repository; everything in
`results/` is aggregated over hundreds of stays. Set `CTADBN_DATA_DIR`, `CTADBN_CACHE` or `CTADBN_RESULTS` to put any
of them elsewhere.

Two environment variables point at the upstream pipelines' output: `CTADBN_MIMIC_SEPSIS` at the MIMIC-sepsis
`processed_files` folder, and `CTADBN_CAREVUE_FILES` at the folder holding the CareVue exports.

## 1. Cohorts

**MIMIC-IV, the development cohort.** Run [MIMIC-sepsis](https://github.com/yongh7/MIMIC-sepsis) (Huang, Yang and
Rahmani, 2025; MIT license) at commit `f12a0e0`: its SQL extraction in `src/`, then `init_preprocess.py` and
`format_traj.py`, which give `processed_files/patient_timeseries_v4.csv` with 35,186 ICU stays. Then

```bash
python -m cohorts.mimic_iv_features      # -> data/mimic_iv_table.csv
```

**MIMIC-III CareVue, the external cohort.** Start from
[mimic_sepsis](https://github.com/microsoft/mimic_sepsis) (the Python port of the AI Clinician cohort; MIT license,
Microsoft) at commit `fce1d05`. The scripts in `cohorts/carevue/` are our additions and changes to it: copy them into
a checkout of that repository and run them in this order.

| Script | What it does |
|---|---|
| `preprocess.py` | database export, with the Charlson index added |
| `sepsis_cohort.py --process_raw` | the sepsis cohort, 5,265 stays |
| `add_charlson.py`, `add_mortality.py` | the Charlson index and the in-hospital death label on the trajectories |
| `features.py` | keep and rename the variables the model uses |
| `impute.py`, `knn_imputer.py` | the imputation the pipeline applies, unchanged in substance |
| `severity_scores.py` | SAPS-II and OASIS for the comparison of Table 4 |
| `participant_flow.py` | the counts of Table S1 (also `flow_without_data.py`, which needs no database) |

They give `data/carevue_table_imputed.csv` and `data/severity_scores_carevue.csv`.

**Both cohorts.**

```bash
python -m cohorts.trim_windows           # windows 1-19; -> data/cohort_mimic_iv.csv, data/cohort_carevue.csv
```

MIMIC-IV keeps windows 1 to 19 of each stay; CareVue keeps 2 to 20 and renumbers them, because its pipeline starts
four hours earlier. A MATLAB version of this step is kept in `cohorts/matlab/create_learning_datasets.m`; the two
agree row for row.

Participant flow, Table S1:

```bash
CTADBN_MIMIC_SEPSIS=... python -m cohorts.participant_flow_mimic_iv
CTADBN_CAREVUE_FILES=... python cohorts/carevue/flow_without_data.py
```

## 2. The modelling files

```bash
python -m cohorts.modelling_tables       # discretise both cohorts into the levels of Table 2
python -m cohorts.standard_sofa          # one standard SOFA score for both
CTADBN_MIMIC_SEPSIS=... python -m cohorts.harmonise_fluids     # one fluid definition for both
CTADBN_MIMIC_SEPSIS=... python -m cohorts.treatment_levels     # the fixed clinical treatment levels
python -m cohorts.table1                 # Table 1
python -m cohorts.pairing_variants       # the two pairings of Fig. S3
```

Each step reads the previous one's file and writes the next, ending in `cache/modelling_mimic_iv.csv` and
`cache/modelling_carevue.csv`, which everything below is fitted and evaluated on.

## 3. Structure and parameters (Algorithm 1)

Fits are resumable: a call works for `CTADBN_BUDGET` seconds (150 by default) and saves, so repeat it until it reports
that it is done. `<tag>` names a structure in `specs/`.

**Stage 1**, the tabular parents, scored together with the latent state:

```bash
python -m learning.stage1_tabular fit    reveal 8 0
python -m learning.stage1_tabular search reveal 8 0 stage1       # repeat fit/search until the structure stops changing
python -m learning.stage1_tabular fit    stage1 8 <seed>          # seeds 0-4
```

Run it for K in {5, 8, 12} and keep the K with the best BIC; that is K = 8, which is the structure `stage1`.

**Stage 2**, the additive links between variables (`CTADBN_MAXADD` caps them at four per variable):

```bash
python -m learning.stage2_links init   stage2
python -m learning.stage2_links search stage2 stage2             # repeat until no link changes
python -m learning.stage2_links fit    stage2 <seed>
```

**Stage 3**, each variable's own value one window earlier:

```bash
python -m learning.stage3_memory stage2 final                    # repeat until it prints "saved"
python -m learning.warm_start    stage2 final <seed>             # seeds 0-4
python -m learning.stage2_links fit final <seed>
```

The start with the highest training log-likelihood is the model the article reports. To skip the searches, keep the
structures in `specs/` where they are and run only the fits.

**The checks of Table S5:**

```bash
python -m learning.ablation_specs                                # the structures of the ablations
python -m learning.stage2_other_start stage2start1 1             # the link search from another EM start
```

## 4. Evaluation, tables and figures

```bash
python -m learning.mortality_node select && python -m learning.mortality_node test
python -m evaluation.mortality_baselines select && python -m evaluation.mortality_baselines test
python -m learning.package_model                 # writes model/ and checks it reproduces these numbers
python -m evaluation.next_window                 # Table 3
python -m evaluation.mortality                   # Table 4
python -m evaluation.subgroups                   # Table S3
python -m evaluation.treatment_response          # Fig. 3a-b
python -m evaluation.link_strength               # Table S4; repeat until it prints the table
python -m evaluation.link_direction              # Table S4
python -m evaluation.link_diagnostics            # Table S2
python -m evaluation.pairing_sensitivity         # Fig. S3
python -m evaluation.ablations                   # Tables S5 and S6
```

The simulation of Section 2.4, which Fig. 2b and Fig. 3c-d draw on:

```bash
python -m inference.simulate prep && python -m inference.simulate prep_iv
python -m inference.simulate A
python -m inference.simulate B policy && python -m inference.simulate B fixed
python -m inference.simulate calib && python -m inference.simulate calib_iv
python -m inference.simulation_checks final
python -m inference.strategy_bootstrap
```

Then the numbers behind the figures, and the figures:

```bash
python -m evaluation.figure_data
python figures/fig1_structure.py                 # Fig. 1, as an editable PowerPoint figure
python figures/fig2_prediction.py                # Fig. 2
python figures/fig3_treatment_response.py        # Fig. 3
python figures/figs_supplement.py                # Figs. S1-S5
```

`figures/data_main/` already holds the numbers the article's figures were drawn from, so the last three commands work
in a fresh clone, with no patient data. `docs/paper_map.md` gives the file behind every table and figure.

## A quick check with no data

```bash
python -m tests.test_fitted_model
```

This builds a short synthetic trajectory, runs it through the packaged model and checks that filtering, the one-step
prediction, the what-if query and the mortality node agree with the model's own structure. It needs `model/` and no
patient data.
