"""Rolling-origin backtesting, accuracy metrics and model selection (FR7, Section 2.2.9).

Origins: 3 rolling origins with an expanding training window, each followed by 12 test
months; the last test period ends at the last data month. If the data is too short for
3 origins with at least 24 training months, fewer origins are used (deviation D3).

Metrics per model x series, pooled over all test months of all origins:
    MAE, RMSE, MAPE (%), MASE.
MASE scales each absolute error by the in-sample seasonal-naive (lag-12) MAE of the
training window it came from, so MASE < 1 means the model beats the seasonal naive
method on the training data.
"""

import time

import numpy as np
import pandas as pd

from engine.models import ALL_MODELS, BASELINE
from engine.reconcile import METHODS, reconcile

N_ORIGINS = 3
TEST_MONTHS = 12
MIN_TRAIN = 24


def origin_ends(n):
    """Index of the last training month for each origin (oldest first)."""
    k = max(1, min(N_ORIGINS, (n - MIN_TRAIN) // TEST_MONTHS))
    return [n - 1 - TEST_MONTHS * i for i in range(k, 0, -1)]


def seasonal_naive_scale(train):
    """In-sample lag-12 MAE for each series of the training window."""
    v = train.values
    return pd.Series(np.mean(np.abs(v[12:] - v[:-12]), axis=0), index=train.columns)


def run_backtest(Y, exog=None, models=ALL_MODELS, log=print):
    """Fit every model at every origin. Returns dict with base forecasts, actuals and scales."""
    folds = []
    timings = {m.name: 0.0 for m in models}
    for fold, end in enumerate(origin_ends(len(Y)), start=1):
        train, test = Y.iloc[:end + 1], Y.iloc[end + 1:end + 1 + TEST_MONTHS]
        ex = exog.iloc[:end + 1] if exog is not None else None
        preds = {}
        for M in models:
            t0 = time.perf_counter()
            preds[M.name] = M().fit(train, ex).predict(TEST_MONTHS)
            timings[M.name] += time.perf_counter() - t0
        log(f"  backtest origin {fold}: train to {train.index[-1]:%b %Y}, "
            f"test {test.index[0]:%b %Y}-{test.index[-1]:%b %Y}")
        folds.append({"fold": fold, "train_end": train.index[-1], "actual": test, "preds": preds,
                      "scale": seasonal_naive_scale(train)})
    return {"folds": folds, "timings": timings}


def error_table(folds, forecasts_by_fold, label):
    """Long table of errors for one set of forecasts (one per fold)."""
    rows = []
    for f, fc in zip(folds, forecasts_by_fold):
        act = f["actual"]
        for col in act.columns:
            scale = f["scale"][col]
            for h, month in enumerate(act.index, start=1):
                y, yhat = act.at[month, col], fc.at[month, col]
                rows.append({"model": label, "series": col, "fold": f["fold"], "month": month, "h": h,
                             "actual": y, "forecast": yhat, "error": y - yhat,
                             "scaled": abs(y - yhat) / scale if scale > 0 else np.nan,
                             "log_error": np.log(y / yhat) if yhat > 0 else np.nan})
    return pd.DataFrame(rows)


def summarise(errors, by=("model", "series")):
    """MAE, RMSE, MAPE, MASE per group. A model with any failed forecast gets no score."""
    rows = []
    for key, d in errors.groupby(list(by), sort=False):
        e = d["error"]
        ok = d["forecast"].notna().all()
        rows.append(dict(zip(by, key), **{
            "MAE": float(np.mean(np.abs(e))) if ok else np.nan,
            "RMSE": float(np.sqrt(np.mean(e ** 2))) if ok else np.nan,
            "MAPE": float(100 * np.mean(np.abs(e) / np.abs(d["actual"]))) if ok else np.nan,
            "MASE": float(d["scaled"].mean()) if ok else np.nan}))
    return pd.DataFrame(rows)


def evaluate(bt, series_order):
    """Metrics for every model x series, the selected model per series and the
    reconciliation comparison."""
    folds = bt["folds"]
    model_names = list(folds[0]["preds"].keys())
    errors = pd.concat([error_table(folds, [f["preds"][m] for f in folds], m) for m in model_names],
                       ignore_index=True)
    metrics = summarise(errors)

    # selection: lowest MASE per series (NFR5: compare with the seasonal naive baseline)
    selected, rows = {}, []
    for s in series_order:
        m = metrics[(metrics["series"] == s) & metrics["MASE"].notna()]
        best = m.loc[m["MASE"].idxmin()]
        base = m.loc[m["model"] == BASELINE, "MASE"]
        base_mase = float(base.iloc[0]) if len(base) else np.nan
        selected[s] = best["model"]
        rows.append({"series": s, "model": best["model"], "MASE": float(best["MASE"]),
                     "baseline_MASE": base_mase, "beats_baseline": bool(best["MASE"] < base_mase)})
    selection = pd.DataFrame(rows)
    metrics["selected"] = [selected[s] == m for m, s in zip(metrics["model"], metrics["series"])]

    # log errors of the selected models (used for the 80% ranges)
    is_sel = [selected[s] == m for m, s in zip(errors["model"], errors["series"])]
    log_errors = errors.loc[is_sel, ["series", "h", "log_error"]].rename(columns={"log_error": "error"})

    # reconciliation comparison: base forecasts = the selected model for each series
    base_by_fold = [pd.DataFrame({s: f["preds"][selected[s]][s] for s in series_order}) for f in folds]
    rec_err = pd.concat([error_table(folds, [reconcile(b, meth) for b in base_by_fold], meth)
                         for meth in METHODS], ignore_index=True)
    recon = summarise(rec_err).rename(columns={"model": "method"})
    return {"metrics": metrics, "selection": selection, "selected": selected,
            "log_errors": log_errors, "reconciliation": recon}
