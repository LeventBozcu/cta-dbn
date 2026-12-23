# CTA-DBN: a treatment-aware dynamic Bayesian network for sepsis trajectories

Code and fitted model for the article *Interpretable sepsis trajectory modeling with a causal treatment-aware dynamic
Bayesian network* (under review). The model describes how nine routinely charted variables move over 4-hour windows in
the ICU, with IV fluids and vasopressors as inputs and a latent severity state of eight levels. Its structure and its
parameters are learned together by structural expectation-maximization (Algorithm 1 of the article) on MIMIC-IV, and
the fitted model is evaluated on the MIMIC-III CareVue subset.

**No patient data are in this repository.** MIMIC-IV and the MIMIC-III Clinical Database CareVue subset are available
to credentialed users on PhysioNet under their data use agreements. Every file here holds either code or numbers
aggregated over hundreds of stays.

## Layout

The folders follow the article's sections, so a result in the paper has one place to look.

| Folder | Section | What it holds |
|---|---|---|
| `ctadbn/` | 2.1-2.4 | the library: the graph and its families, the data loader, the structure and link searches, the mortality node, the evaluation metrics, and the fitted model's interface |
| `cohorts/` | 2.1 | cohort building and the discretised modelling files, including the CareVue pipeline |
| `learning/` | 2.3 | the three stages of Algorithm 1, the mortality node and the packaging step |
| `inference/` | 2.4 | filtering, 24-hour simulation and the treatment-strategy contrasts |
| `evaluation/` | 2.5, 3 | Tables 3 and 4, the supplementary tables, the link analyses and the numbers behind the figures |
| `figures/` | 3 | the three figure scripts and the aggregate numbers they draw |
| `model/` | - | the fitted model: tables, mortality node, a pgmpy export and `MODEL_CARD.md` |
| `specs/` | 2.3 | the learned structures as JSON, to refit parameters without repeating the search |
| `results/` | 3 | the aggregate result files that the article reports |
| `docs/` | - | [`reproduce.md`](docs/reproduce.md), every command in order, and [`paper_map.md`](docs/paper_map.md), each table and figure against the script that writes it |

`ctadbn.paths` decides where everything is read and written: `data/` for the two cohort files, `cache/` for the
patient-level intermediates, `results/` for aggregates, `model/`, `specs/` and `figures/`. Point `CTADBN_DATA_DIR`,
`CTADBN_CACHE` or `CTADBN_RESULTS` elsewhere to keep patient-level files off a shared disk.

## Use the fitted model

The variables, their levels and the structure are described in [`model/MODEL_CARD.md`](model/MODEL_CARD.md).

```python
from ctadbn import fitted as fm

M = fm.load()                               # tables, structure, mortality node
D, T = fm.prepare(df)                       # df: one modelling file, one row per stay and 4-hour window
alpha, prior = fm.filter_posterior(M, D)    # P(H_t | x_1:t) for every window
pred = fm.one_step(M, D, alpha, prior)      # next-window distribution of each state variable
risk = fm.mortality(M, D, T, alpha)         # in-hospital death from the last window, Eq. (3)
```

A what-if query sets the treatment of chosen windows and leaves the rest of the history as recorded, which is the
do-operator contrast of Eq. (5):

```python
rows = ...                                            # the windows to intervene on
p_fluid = fm.whatif(M, D, alpha, rows, iv=2, vp=0)    # 1-2 L of fluid, no vasopressor
p_none = fm.whatif(M, D, alpha, rows, iv=0, vp=0)
contrast = (p_fluid[:, 1, 1:].sum(1) - p_none[:, 1, 1:].sum(1)).mean()   # change in P(next MAP >= 65 mmHg)
```

The same model is also available for pgmpy, as a `DynamicBayesianNetwork` over two time slices:

```python
import gzip, pickle
m = pickle.load(gzip.open("model/cta_dbn_pgmpy.pkl.gz"))
```

`python model/export_pgmpy.py` rebuilds that file from the tables and checks it: every conditional distribution is
normalized, and an exact query on the unrolled network equals a direct computation.
`python model/check_pgmpy_vs_package.py <modelling file>` compares the two versions on real stays; the largest
difference in our run was 7e-16.

`model/cta_dbn_final.npz` and `model/cta_dbn_pgmpy.pkl.gz` are 80-90 MB each and are tracked with Git LFS
(`.gitattributes`); run `git lfs install` before cloning or pushing.

## Reproduce the results

Python 3.10 or later and `pip install -r requirements.txt`. The scripts are run as modules from this folder, so the
library resolves without installing anything:

```bash
python -m learning.stage1_tabular fit stage1 8 0
python -m evaluation.next_window
python figures/fig2_prediction.py
```

Rebuilding the cohorts needs a PostgreSQL copy of each database and about a day of compute;
[`docs/reproduce.md`](docs/reproduce.md) gives every command in order, including the two upstream pipelines the cohorts
are built on. With the fitted model and the committed aggregates, the figures and the mortality table can be redrawn
without any patient data.

## Citation

If you use this code or the fitted model, please cite the article (details to follow) and:

- L. Bozcu and H. Mirinejad, "Interpretable causal modeling of sepsis trajectories using dynamic Bayesian networks,"
  IEEE EMBC, 2026.
- Y. Huang, Z. Yang and A. M. Rahmani, "MIMIC-Sepsis: a curated benchmark for modeling and learning from sepsis
  trajectories in the ICU," arXiv:2510.24500, 2025.
- M. Komorowski, L. A. Celi, O. Badawi, A. C. Gordon and A. A. Faisal, "The Artificial Intelligence Clinician learns
  optimal treatment strategies for sepsis in intensive care," Nature Medicine 24, 1716-1720, 2018.
- A. E. W. Johnson et al., "MIMIC-IV, a freely accessible electronic health record dataset," Scientific Data 10, 1,
  2023; A. Johnson, T. Pollard and R. Mark, "MIMIC-III Clinical Database CareVue subset," PhysioNet, 2022.

## License

MIT, in [`LICENSE`](LICENSE). The CareVue pipeline in `cohorts/carevue/` extends Microsoft's mimic_sepsis code, also
MIT, whose license is kept beside it in `cohorts/carevue/LICENSE-mimic_sepsis`.
