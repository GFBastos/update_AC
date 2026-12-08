"""Relative importance ("weights") of the variables in a linear regression.

The weight of a variable is its *general dominance* (Budescu, 1993; Azen and
Budescu, 2003): the average increase in R^2 when the variable is added to a
model, averaged over every possible subset of the other variables. The
weights of all variables add up exactly to the R^2 of the full model, so they
can be read as "share of the explained variance".

A categorical variable is treated as ONE variable (its whole set of dummies
enters or leaves the model together), so a variable with many categories is
not split into pieces.

All 2^p subset models are fitted from the cross-product matrix of the
centred data (computed once), which makes the 65,535 regressions of a
16-variable model take a few seconds.
"""

from __future__ import annotations

from itertools import combinations
from math import comb

import numpy as np
import pandas as pd


def design_matrix(df: pd.DataFrame, variables: list[str],
                  references: dict[str, str] | None = None) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Build the dummy-coded design matrix and remember which columns belong to which variable.

    Categorical (or text) variables are dummy coded with the given reference
    category (the first category when none is given); numeric variables are
    used as they are.
    """
    references = references or {}
    parts, groups = [], {}
    for var in variables:
        col = df[var]
        if not pd.api.types.is_numeric_dtype(col) or pd.api.types.is_bool_dtype(col):
            col = col.astype("category").cat.remove_unused_categories()
            levels = list(col.cat.categories)
            ref = references.get(var, levels[0])
            dummies = pd.get_dummies(col, prefix=var, prefix_sep=": ", dtype=float)
            dummies = dummies.drop(columns=f"{var}: {ref}")
            parts.append(dummies)
            groups[var] = list(dummies.columns)
        else:
            parts.append(col.astype(float).rename(var))
            groups[var] = [var]
    return pd.concat(parts, axis=1), groups


def dominance_weights(df: pd.DataFrame, outcome: str, variables: list[str],
                      references: dict[str, str] | None = None) -> tuple[pd.Series, float]:
    """General dominance weights of each variable, and the R^2 of the full model.

    ``df`` must already be restricted to complete cases, so that every subset
    model is fitted on exactly the same rows.
    """
    if df[variables + [outcome]].isna().any().any():
        raise ValueError("dominance_weights needs complete cases: drop missing values first")
    X, groups = design_matrix(df, variables, references)
    Xc = X.to_numpy() - X.to_numpy().mean(axis=0)
    yc = df[outcome].to_numpy(dtype=float) - df[outcome].mean()
    xtx, xty, yty = Xc.T @ Xc, Xc.T @ yc, yc @ yc

    index = {col: i for i, col in enumerate(X.columns)}
    cols_of = [np.array([index[c] for c in groups[v]]) for v in variables]
    p = len(variables)

    r2 = np.zeros(2 ** p)
    for mask in range(1, 2 ** p):
        cols = np.concatenate([cols_of[i] for i in range(p) if mask >> i & 1])
        b = np.linalg.lstsq(xtx[np.ix_(cols, cols)], xty[cols], rcond=None)[0]
        r2[mask] = xty[cols] @ b / yty

    weights = {}
    for i, var in enumerate(variables):
        others = [j for j in range(p) if j != i]
        total = 0.0
        for k in range(p):
            gains = [r2[sum(1 << j for j in subset) | 1 << i] - r2[sum(1 << j for j in subset)]
                     for subset in combinations(others, k)]
            total += np.mean(gains)
        weights[var] = total / p
    return pd.Series(weights, name="weight"), float(r2[-1])


def check_sum(weights: pd.Series, r2: float) -> None:
    """General dominance weights must add up to the full-model R^2."""
    assert abs(weights.sum() - r2) < 1e-8, (weights.sum(), r2)


def n_subset_models(p: int) -> int:
    """Number of regressions fitted by the dominance analysis of p variables."""
    return sum(comb(p, k) for k in range(1, p + 1))
