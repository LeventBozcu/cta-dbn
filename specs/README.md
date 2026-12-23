# Learned structures

The structures found by the search of Algorithm 1, as JSON. Copy a file here into `cache/` (or point `CTADBN_CACHE`
at this folder) to refit parameters without repeating the search.

Column numbers: 0 AL, 1 MAP, 2 PF, 3 SC, 4 PC, 5 GCS, 6 TB, 7 CFB, 8 IV, 9 VP, 10 SOFA, 12 baseline covariates B,
13-21 each state variable one window earlier (5 = none, at a stay's first window). A parent `[col, 1]` is read from
the previous window, `[col, 0]` from the current one.

| File | Structure |
|---|---|
| `spec_reveal.json` | the start of Stage 1: the conference model's parent sets, with the treatments as inputs |
| `spec_embc.json` | the conference model's structure, kept for the comparison in the text |
| `spec_stage1.json` | after Stage 1, the tabular parents scored together with the latent state |
| `spec_stage2.json`, `linkspec_stage2.json` | after Stage 2, the 30 additive links between state variables |
| `spec_final.json`, `linkspec_final.json` | the final model, after Stage 3 adds each variable's own value one window earlier |
| `spec_stage1empty.json` | sensitivity check: Stage 1 started from an empty structure (Table S5) |
| `linkspec_coreonly.json`, `linkspec_memoryonly.json` | the ablations of Table S6: neither links nor memory, and memory without links |

`spec_*.json` holds the structure as a table of parents, which `ctadbn.search` reads; `linkspec_*.json` adds the list of
links that enter additively, which `ctadbn.additive` reads. The two describe the same model.
