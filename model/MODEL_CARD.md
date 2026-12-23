# CTA-DBN — the fitted model

The model packaged in this folder: the structure `final` of `specs/`, fitted on MIMIC-IV, with the mortality node of
Eq. (3). Everything below was measured on the external MIMIC-III CareVue cohort unless it says otherwise. The article's
Section 2 describes the model; this card records what the files hold and what the model does.

## What it is
A treatment-aware dynamic Bayesian network for 4-h sepsis trajectories, with a mortality node.
- **Latent state:** an 8-state latent severity H.
- **Variables:** 9 discretised state variables:
  - lactate, MAP, PaO2/FiO2, creatinine, platelets, GCS, bilirubin: the paper's bins
  - cumulative fluid balance: harmonised definition (below)
  - SOFA: standard SOFA (below)
- **Treatments:** IV fluids and vasopressor, 5 levels each, on fixed clinical bins (below).
- **Baseline:** age, sex, Charlson index.

## Structure (structural EM with BIC on MIMIC-IV; learning/stage1_tabular.py stage 1, learning/stage2_links.py stage 2 with MAXADD=4, learning/stage3_memory.py stage 3; Fig. 1, Algorithm 1)
- **Treatments are inputs.** They change the latent state but are not predicted from it:
  - H_t+1 <- H_t, IV_t, VP_t
  - IV_t <- MAP_t, CFB_t and VP_t <- AL_t, MAP_t (policy model, independent of H)
- **Every state variable at t+1** has a tabular core with H_t+1: its own value at t, plus IV_t for MAP and CFB (table theta).
- **30 additive inter-state arcs** (stage 2; 1-4 per variable; each an additive log-odds table phi, 16 parameters):
  - AL <- GCS, TB, CFB, SOFA; MAP <- AL, PC, GCS, SOFA; PF <- SC, GCS, TB, SOFA; SC <- MAP, SOFA; PC <- TB, CFB, SOFA;
    GCS <- SC, PC, TB, SOFA; TB <- SOFA; CFB <- AL, MAP, SC, SOFA; SOFA <- PF, SC, GCS, TB.
- **Own value one window earlier** (stage 3; additive table psi, 6 levels x 5 = 20 parameters per variable; level 5 = "none" in a stay's first window). Kept for all 9 variables (BIC gain when added: MAP 7,814; CFB 3,324; GCS 726; PF 560; SC 390; PC 210; SOFA 192; AL 128; TB 51).
- **Family equation:**
  log P(x'_t+1 | .) = theta[x_t, h, x'] + sum_i phi_i[z_i,t, x'] + psi[x_t-1, x'] - log normaliser.
- **Strongest terms** (drop-one log-likelihood loss, nats per 1,000 training transitions; results/link_strength.csv):
  - own history: MAP 20.7, CFB 7.8, SOFA 4.7, PF 3.2, GCS 2.3, SC 1.2, PC 0.9, AL 0.7, TB 0.5
  - between variables: TB/SC/PF/GCS -> SOFA 14.0/13.1/10.3/7.2; SOFA -> GCS 3.6; SOFA -> MAP 2.2; PC -> GCS 1.2; SC -> CFB 1.1
  - Two stage-2 arcs have a small negative drop-one BIC change in the final model (PF <- TB -0.9; AL <- CFB -41.0). The stages are sequential, so they are kept.
- **Why additive:** with K = 8, a tabular extra parent costs 640 parameters; BIC rejected all 87 tabular candidates, and 27 of the 30 accepted arcs gain less than a tabular arc would cost.
- **First window:** H_1 <- baseline; all 9 variables depend on H_1.
- **Mortality node** (in-hospital death, last window):

  P(R=1 | x_1:T) = sum_h P(H_T = h | x_1:T) * sigmoid(b0 + beta . [last-window bins of all 8 states, SOFA, IV, VP, age, sex, CCI] + gamma_h)

- **Size:** 5,418 transition parameters (stage 1: 5,398; after stage 2: 5,238). K = 8 by BIC in stage 1. Final BIC 3,946,815 (after stage 2: 3,979,584).
- **Starts:** the final structure was fitted from each of the 5 EM starts; start 0 has the highest training log-likelihood (-4,460,491.3).

## Data (identical definitions in both cohorts; Table 1 = results/table1_cohorts.csv)
- **Training:** MIMIC-IV (35,186 stays, 526,528 windows).
- **Test:** MIMIC-III CareVue (5,129 stays, 67,178 windows; the file starts at each stay's second window).
- **SOFA:** standard SOFA from the same imputed per-window values (cohorts/standard_sofa.py).
  - Respiratory 3-4 requires ventilation.
  - Cardiovascular uses MAP and the norepinephrine-equivalent dose.
  - Renal uses creatinine and 24-h urine output.
- **Fluid volume** (cohorts/harmonise_fluids.py): the AI Clinician definition, which CareVue already used.
  - Tonicity-equivalent volume; infusions prorated by their overlap with each window; boluses counted in the window they start.
- **Fluid balance:** running in-trajectory sum of window input minus urine output, in litres, with the paper's edges 0/1/2/3.
- **Treatment levels** (cohorts/treatment_levels.py; Tang et al. 2020 ICML; Sun & Tang 2025 ML4H, Table 2 at a 4-h step). Same edges in both cohorts; nothing is estimated from the data.

  | Level | IV fluid in the 4-h window | Vasopressor: max norepinephrine-equivalent rate |
  |---|---|---|
  | 0 | none | none |
  | 1 | < 500 mL | < 0.08 ug/kg/min |
  | 2 | 500 to < 1,000 mL | 0.08 to < 0.20 |
  | 3 | 1,000 to < 2,000 mL | 0.20 to < 0.45 |
  | 4 | >= 2,000 mL | >= 0.45 |

  - Norepinephrine-equivalent conversion in both cohorts: the AI Clinician factors (epinephrine 1, vasopressin x5 per U/min, phenylephrine x0.45, dopamine x0.01).
  - Shares of all windows, MIMIC-IV / CareVue (Fig. S5):
    - IV levels 0-4: 38.4 / 49.1 / 7.2 / 4.1 / 1.1% and 27.8 / 60.6 / 8.2 / 2.7 / 0.8%.
    - VP levels 0-4: 83.2 / 4.1 / 4.5 / 4.9 / 3.2% and 85.8 / 4.7 / 3.0 / 3.4 / 3.1%.
  - `ctadbn.fitted.action_code(iv_ml_per_4h, vp_ug_kg_min)` converts raw doses to the action code.
- **Mortality label:** hospital_expire_flag in both cohorts.
- **Sex** is coded 0/1 in the source tables; 1 is very likely female (44.6% / 45.3%). Confirm with the extraction code before reporting.

## Fitting
- Exact forward-backward EM with BDeu pseudo-counts and threshold 1e-5; additive tables by L-BFGS inside EM.
- Stage 3 was initialised from the stage-2 fit (each CPT broadcast over the new axis, learning/warm_start.py) and refit by EM from each of the 5 starts.
- Mortality node: EM over H with a ridge logistic M-step (lambda = 1), selected on a 20% MIMIC-IV hold-out.

## Files
| File | Contents |
|---|---|
| `cta_dbn_final.npz` | the conditional probability tables, the structure and a short description (`links_between_variables`, `own_history_terms`) |
| `mortality_node.npz`, `mortality_node.json` | the coefficients of the mortality node |
| `cta_dbn_pgmpy.pkl.gz` | the same transition model as a pgmpy `DynamicBayesianNetwork` (two time slices) |
| `export_pgmpy.py`, `check_pgmpy_vs_package.py` | rebuild that export from the npz file, and compare the two on real stays |
| `ctadbn/fitted.py` | `load`, `prepare` (adds the previous-window columns 13-23), `action_code`, `filter_posterior`, `one_step`, `whatif`, `mortality` (needs ctadbn/dbn.py) |
| `results/treatment_response.csv` | the numbers below (evaluation/treatment_response.py) |

`learning/package_model.py` rebuilds the package and checks that the API reproduces the CareVue results exactly (sum of per-variable log-losses 4.9486; mortality AUROC 0.7885).

## Transition model, CareVue (one-step predictions conditioned on the full history)
| | Joint log-loss, 9 states | Sum of 9 log-losses | Table 3 mean JS | AUROC next MAP >= 65 |
|---|---|---|---|---|
| Conference model (EMBC 2026) as published | 5.479 | 5.501 | 0.0117 | 0.569 |
| Conference structure, refitted on this data, converged EM (3 starts) | 5.101 | 5.174 | 0.0088 | 0.565 |
| Counting baseline (same data) | 5.178 | 5.178 | 0.0093 | 0.570 |
| **Final DBN** (chosen start; mean of 5 starts) | **4.688** (4.684) | **4.949** (4.944) | **0.0072** (0.0072) | 0.621 (0.622) |

Paired stay-bootstrap of the per-transition joint log-loss:
- Final DBN vs the refitted conference structure (its best-likelihood start): -0.401 nats [-0.413, -0.390]; lower in 88% of stays (e^0.401 = 1.49).
- Final DBN vs counting: -0.490 [-0.505, -0.477]; lower in 90% of stays (e^0.490 = 1.63).
- Per-variable JS divergence is lower than the refitted conference structure's for all 9 variables (results/table3_nextwindow.csv).

## 24-h simulation, CareVue (inference/simulate.py, inference/simulation_checks.py; 200 trajectories per start window)
- From each stay's first window, with observed treatments, AUROC at 24 h (model vs "same as now"): MAP < 65 0.687 vs 0.615; SOFA >= 10 0.851 vs 0.715; lactate >= 4 0.829 vs 0.803.
- After a hypotensive window (6,224 windows), predicted vs observed P(MAP >= 65): 4 h 0.429 / 0.431; 12 h 0.612 / 0.573; 24 h 0.743 / 0.632. MIMIC-IV at 24 h: 0.724 / 0.625.
- Strategies vs no treatment, change in P(MAP >= 65), fluid / vasopressor / both: one decision then observed care 4 h +0.139 / +0.112 / +0.160, 12 h +0.057 / +0.063 / +0.079, 24 h +0.022 / +0.027 / +0.033; kept for 24 h, at 24 h +0.153 / +0.110 / +0.175.

## Mortality, CareVue (in-hospital death; 5,129 stays, 790 deaths)
| | AUROC [95% CI] | Brier | ECE | Calibration slope |
|---|---|---|---|---|
| Conference outcome model (EMBC 2026) as published | 0.755 | 0.118 | 0.042 | 0.63 |
| Conference-style outcome model (tabular R, 5 latent states), refitted on this data | 0.759 [0.741, 0.777] (p = 0.002) | 0.115 | 0.034 | 0.66 |
| **Final DBN mortality node** | **0.789 [0.771, 0.805]** | 0.108 | 0.022 | 0.81 |
| Logistic regression, same inputs | 0.784 (p = 0.012) | 0.109 | 0.026 | 0.77 |
| GBDT, same inputs | 0.790 (p = 0.62) | 0.108 | 0.020 | 0.82 |
| SAPS-II / OASIS | 0.698 / 0.642 (p = 0.002) | | | |

The p-values are paired bootstrap tests against the final node. PR-AUC 0.456; O/E 0.95.
Subgroups (Table S3; results/subgroup_ci.csv), AUROC: sex coded 1 / 0 0.793 / 0.785; age < 65 / >= 65 0.828 / 0.753; last-window SOFA < 6 / >= 6 0.728 / 0.727. Calibration slope is lowest at age >= 65 (0.75) and SOFA >= 6 (0.72).

## What-if contrasts (CareVue hypotensive windows; change in P(MAP_t+1 >= 65 mmHg) vs no treatment; SOFA 0-2 / 3 / 4, i.e. < 6 / 6-9 / >= 10)
| Dose | Final DBN | Range over 5 EM starts |
|---|---|---|
| Fluid < 500 mL | +0.119 / +0.102 / +0.067 | 0.119-0.142 / 0.102-0.119 / 0.067-0.082 |
| Fluid 500 to < 1,000 mL | +0.135 / +0.123 / +0.092 | 0.135-0.160 / 0.123-0.138 / 0.092-0.109 |
| Fluid 1 to < 2 L | +0.125 / +0.132 / +0.109 | 0.125-0.163 / 0.130-0.143 / 0.104-0.116 |
| Fluid >= 2 L | +0.104 / +0.126 / +0.128 | 0.104-0.158 / 0.111-0.143 / 0.116-0.160 |
| Vasopressor < 0.08 | +0.043 / +0.033 / +0.016 | 0.043-0.082 / 0.028-0.060 / 0.016-0.042 |
| Vasopressor 0.08 to < 0.20 | +0.058 / +0.030 / +0.009 | 0.025-0.060 / 0.009-0.042 / 0.009-0.028 |
| Vasopressor 0.20 to < 0.45 | +0.051 / +0.028 / +0.005 | 0.029-0.051 / 0.014-0.035 / -0.006-0.021 |
| Vasopressor >= 0.45 | +0.012 / +0.003 / -0.010 | 0.012-0.032 / -0.000-0.020 / -0.011-0.011 |

Any dose vs none (mean of levels 1-4):

| | Vasopressor | Fluid |
|---|---|---|
| Final DBN [95% stay-bootstrap CI] | +0.041 [0.037, 0.046] / +0.023 [0.019, 0.028] / +0.005 [0.002, 0.009] | +0.121 [0.117, 0.124] / +0.121 [0.117, 0.125] / +0.099 [0.095, 0.103] |
| Range over 5 EM starts | 0.034-0.054 / 0.017-0.039 / 0.003-0.025 | 0.121-0.150 / 0.119-0.135 / 0.095-0.112 |
| Refitted conference structure, range over 3 EM starts | 0.013-0.154 / 0.010-0.145 / 0.012-0.055 | 0.142-0.160 / 0.135-0.144 / 0.100-0.116 |

Figures: Fig. 3a-b (dose response), Fig. S3 (pairing).

## Limitations
- **What-ifs depend on the state-treatment pairing** (evaluation/pairing_sensitivity.py; results/pairing_sensitivity.csv; final structure fitted both ways from start 0, identical CareVue rows). Next-window pairing leaves transition accuracy nearly unchanged (JS 0.0074 vs 0.0073) but moves the any-dose contrasts from fluid +0.111 / +0.111 / +0.094 and vasopressor +0.039 / +0.023 / +0.005 to fluid +0.029 / +0.051 / +0.045 and vasopressor -0.006 / -0.020 / -0.034, consistent with confounding by indication.
- **What-ifs are model-based, not causal effects.** They adjust for the current state, the previous value of each variable and the latent state, not for full treatment history. The spread across EM starts (up to about 0.05) is much larger than the sampling CI.
- **24-h simulation remains optimistic about recovery from hypotension** (0.74 predicted vs 0.63 observed at 24 h, also in the training data); compare strategies with each other rather than reading absolute 24-h values.
- **Next-window MAP recovery:** discrimination is modest (AUROC about 0.62).
- **Mortality:** the node matches GBDT and is slightly above logistic regression on the same inputs.
- **Documentation differences** between CareVue and MetaVision remain:
  - CareVue records fluids as boluses only.
  - Urine output is often recorded as 0 mL.
- **Fluid levels are skewed by design:** most windows with any fluid fall below 500 mL per 4 h (maintenance and carrier volumes); levels 3-4 are 5% of MIMIC-IV windows.
- **CareVue trajectories start at the second window.** State and treatment come from the same 4-h window.
