# Where each result comes from

Every table, figure and equation of the article and its supplement, against the file that produces it. Equation and
section numbers are the article's; `results/` and `figures/` are the folders of this repository.

## Equations

| Equation | Implemented in |
|---|---|
| (1) factorisation of a trajectory | `ctadbn/dbn.py` (`spec_from`, `forward`, `estep`) |
| (2) additive log-linear family | `ctadbn/additive.py` (`loglin`, `mstep`) |
| (3) mortality node | `ctadbn/mortality.py` (`fit_node`, `predict_node`) |
| (4) BIC score | `ctadbn/search.py` (`score_x`, `score_h`), `ctadbn/additive.py` (`n_params`) |
| (5) treatment contrast under the do-operator | `ctadbn/fitted.py` (`whatif`), `inference/simulate.py` |
| Algorithm 1 | `learning/stage1_tabular.py`, `learning/stage2_links.py`, `learning/stage3_memory.py` |

## Main text

| Item | Script | File |
|---|---|---|
| Table 1 cohort characteristics | `cohorts/table1.py` | `results/table1_cohorts.csv` |
| Table 2 variables and levels | `cohorts/modelling_tables.py`, `cohorts/treatment_levels.py` | `results/treatment_levels.csv`, `results/levels_grid.csv` |
| Table 3 next-window prediction | `evaluation/next_window.py` | `results/table3_nextwindow.csv` |
| Table 4 in-hospital mortality | `evaluation/mortality.py` | `results/table4_mortality.csv` (committed) |
| Fig. 1 model structure | `figures/fig1_structure.py` | `figures/Fig1_framework.pptx` |
| Fig. 2 prediction | `figures/fig2_prediction.py` | `figures/Fig2_prediction.png` |
| Fig. 3 treatment response | `figures/fig3_treatment_response.py` | `figures/Fig3_treatment_response.png` |

Fig. 2 draws on `inference/simulate.py` (panels a-b), `results/table4_mortality.csv` (panel c) and
`evaluation/figure_data.py` (panel d); Fig. 3 on `evaluation/treatment_response.py` (panels a-b) and
`inference/simulate.py` with `inference/strategy_bootstrap.py` (panels c-d).

## Supplement

| Item | Script | File |
|---|---|---|
| Table S1 participant flow | `cohorts/participant_flow_mimic_iv.py`, `cohorts/carevue/participant_flow.py`, `cohorts/carevue/flow_without_data.py` | `results/flow_mimiciv.csv`, `flow_carevue.csv` (written where `participant_flow.py` runs), `results/flow_carevue_nodata.csv` (committed) |
| Table S2 structures at each stage | `evaluation/link_strength.py`, `evaluation/link_diagnostics.py` | `results/structure_comparison.csv`, `results/link_diagnostics.csv` |
| Table S3 mortality by subgroup | `evaluation/subgroups.py` | `results/subgroup_ci.csv`, `results/subgroup_auroc_diff.csv` |
| Table S4 the learned links | `evaluation/link_strength.py`, `evaluation/link_direction.py` | `results/link_strength.csv`, `results/link_direction.csv` |
| Table S5 sensitivity to initialization | `learning/ablation_specs.py`, `learning/stage2_other_start.py`, `evaluation/ablations.py` | `results/ablation_init_sensitivity.csv`, `results/ablation_link_stability.csv` |
| Table S6 links and memory | `evaluation/ablations.py`, `inference/simulation_checks.py` | `results/ablation_2x2.csv` |
| Fig. S1 simulated event rates | `figures/figs_supplement.py` | `figures/FigS1_event_rates.png` |
| Fig. S2 mortality curves | `figures/figs_supplement.py` | `figures/FigS2_mortality_roc_pr.png` |
| Fig. S3 pairing sensitivity | `cohorts/pairing_variants.py`, `evaluation/pairing_sensitivity.py`, `figures/figs_supplement.py` | `figures/FigS3_pairing.png` |
| Fig. S4 latent severity | `inference/simulate.py`, `figures/figs_supplement.py` | `figures/FigS4_latent_severity.png` |
| Fig. S5 treatment levels | `figures/figs_supplement.py` | `figures/FigS5_treatment_levels.png` |

## The numbers the figures draw

`evaluation/figure_data.py` writes `figures/data/`; `figures/data_main/` holds the same numbers for the figures as the
article shows them, so Figs. 1-3 and S1-S5 can be redrawn with numpy, pandas and matplotlib and no patient data.

| File | Holds |
|---|---|
| `structure.json` | the families, the links and the mortality node's inputs, read by Fig. 1 |
| `transition_by_start.csv` | per-variable log-loss and Jensen-Shannon divergence, for every EM start |
| `mortality_calibration.csv`, `mortality_summary.csv` | calibration deciles, AUROC and PR-AUC of each mortality model |
| `treatment_response.csv` | the dose-response contrasts, under both pairings |
| `treatment_levels.csv` | the share of windows at each treatment level |
| `mortality_roc.csv`, `mortality_pr.csv` | the ROC and precision-recall curve points of Fig. S2 |
| `sim_*.csv` | the simulation results: event rates, recovery, strategies, latent severity |
| `link_strength.csv` | the drop-one value of each learned link |

The curve points of Fig. S2 are the coordinates of the two curves, one point per threshold, computed from the per-stay
predictions by `evaluation/figure_data.py`; they carry no patient-level field.
