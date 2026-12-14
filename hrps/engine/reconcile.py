"""Hierarchical reconciliation (Section 2.2.7).

The hierarchy has two levels: the hospital total and its k departments. Series are always
ordered [total, dept_1 .. dept_k]. The summing matrix S maps the k department values to all
k+1 series:

        S = [ 1 1 ... 1 ]      (total = sum of departments)
            [ I_k       ]      (each department is itself)

Reconciled forecasts:  y_tilde = S (S' W^-1 S)^-1 S' W^-1 y_hat
    OLS           : W = identity
    WLS structural: W = diag(S 1) = diag(k, 1, ..., 1), i.e. each series is weighted by the
                    number of departments it contains (the method used for final forecasts)
    Bottom-up     : y_tilde = S y_hat_departments (the total forecast is ignored)
"""

import numpy as np
import pandas as pd

METHODS = ["base", "bottom_up", "ols", "wls_struct"]
METHOD_LABELS = {"base": "Base (not reconciled)", "bottom_up": "Bottom-up", "ols": "OLS",
                 "wls_struct": "WLS (structural scaling)"}


def summing_matrix(k):
    return np.vstack([np.ones((1, k)), np.eye(k)])


def reconcile(base, method="wls_struct"):
    """base: DataFrame, months x [total, depts...]. Returns a DataFrame of the same shape."""
    yhat = base.values.T                       # (k+1) x months
    k = yhat.shape[0] - 1
    S = summing_matrix(k)
    if method == "base":
        return base.copy()
    if method == "bottom_up":
        ytil = S @ yhat[1:]
    else:
        w = np.ones(k + 1) if method == "ols" else S.sum(axis=1)   # structural: row sums of S
        Winv = np.diag(1.0 / w)
        G = np.linalg.solve(S.T @ Winv @ S, S.T @ Winv)            # (S'W^-1 S)^-1 S'W^-1
        ytil = S @ G @ yhat
    return pd.DataFrame(ytil.T, index=base.index, columns=base.columns)


def coherence_error(frame):
    """Largest relative gap between the total and the sum of departments (0.0001 = 0.01%)."""
    total = frame.iloc[:, 0]
    return float(((frame.iloc[:, 1:].sum(axis=1) - total).abs() / total.abs()).max())
