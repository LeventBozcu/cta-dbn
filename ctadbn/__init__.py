"""CTA-DBN: a treatment-aware dynamic Bayesian network of sepsis trajectories.

    paths       where the repository keeps its files
    data        cohort and modelling files, and the row layout the model reads     Section 2.1
    dbn         the model and exact forward-backward EM                            Section 2.2, Eq. (1)
    additive    additive links between state variables                             Section 2.2, Eq. (2)
    search      structure search over tabular parent sets                          Section 2.3
    mortality   the in-hospital mortality node                                     Section 2.2, Eq. (3)
    fitted      load and use the fitted model                                      Sections 2.2 and 2.4
    evaluation  scoring on the external cohort                                     Section 2.5
"""
__all__ = ["additive", "data", "dbn", "evaluation", "fitted", "mortality", "paths", "search"]
__version__ = "1.0.0"
