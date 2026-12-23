"""Nearest-neighbour imputer used by impute.py, in NumPy alone."""

# Part of the CareVue cohort build (Section 2.1). Run from a checkout of https://github.com/microsoft/mimic_sepsis
# at commit fce1d05, with this file copied into it. See cohorts/README.md for the order of the steps.
import numpy as np


class KNN:
    """
    Lightweight drop-in replacement for fancyimpute.KNN, implemented in pure NumPy.

    Behavior (by design):
    - Rows are samples, columns are features.
    - Missing values are encoded as np.nan.
    - Distance between two rows is the *mean squared difference* over features
      where BOTH rows are observed (not NaN).
    - For each row with missing values, we find the k nearest neighbours
      (smallest distance) and impute each missing feature as the mean of that
      feature among the neighbours that have it observed.

    Methods:
    - fit_transform(X): returns an imputed copy of X.
    - complete(X): alias for fit_transform(X), to match fancyimpute API.
    """

    def __init__(self, k=3, verbose=False, **kwargs):
        self.k = k
        self.verbose = verbose
        # kwargs accepted for API compatibility but ignored

    def fit_transform(self, X):
        X = np.asarray(X, dtype=float)
        X_filled = X.copy()

        n_samples, n_features = X.shape
        missing_mask = np.isnan(X)

        for i in range(n_samples):
            # If no missing values in this row, skip
            if not missing_mask[i].any():
                continue

            row = X[i, :]

            # We'll compute distances from row i to every other row j
            # based only on features where BOTH rows have data.
            dists = np.full(n_samples, np.inf, dtype=float)

            for j in range(n_samples):
                if i == j:
                    continue

                # Valid positions where both i and j are non-NaN
                valid_ij = (~np.isnan(row)) & (~np.isnan(X[j, :]))
                n_valid = valid_ij.sum()

                if n_valid == 0:
                    continue  # no overlap, leave distance as inf

                diff = row[valid_ij] - X[j, valid_ij]
                # mean squared difference, as in fancyimpute docs
                msd = np.mean(diff ** 2)
                dists[j] = msd

            # Indices of k nearest neighbours (excluding inf distances)
            nn_idx = np.argsort(dists)[: self.k]
            nn_idx = nn_idx[np.isfinite(dists[nn_idx])]

            if nn_idx.size == 0:
                # No usable neighbours; leave this row as-is
                continue

            # For each missing feature in this row, impute using neighbour mean
            missing_cols = np.where(missing_mask[i])[0]
            for col in missing_cols:
                neigh_vals = X[nn_idx, col]
                neigh_vals = neigh_vals[~np.isnan(neigh_vals)]
                if neigh_vals.size == 0:
                    # No neighbour has this feature; leave NaN
                    continue
                X_filled[i, col] = neigh_vals.mean()

            if self.verbose and (i % 1000 == 0):
                print(f"KNN imputation: processed row {i}/{n_samples}")

        return X_filled

    # fancyimpute.KNN exposes .complete(X); keep the same API
    def complete(self, X):
        return self.fit_transform(X)
