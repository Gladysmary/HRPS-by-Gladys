"""The whole forecasting process of Section 3.3.3, from a cleaned dataset to final forecasts.

    run_pipeline(long, currency)        steps 2-8: hierarchy, backtest, selection, final
                                        forecasts, reconciliation, 80% ranges
    temporal_view(...)                  monthly / quarterly / annual views
    append_new_months(history, new)     step 9 (FR15): validate and clean new months
    compute_alerts(new, previous_fc)    step 9 (FR16): actuals outside the previous 80% range

Command line (prints timings, NFR2):
    python -m engine.pipeline data/uploads/TH01_upload.csv --currency NGN
"""

import argparse
import time

import numpy as np
import pandas as pd

from engine import TOTAL
from engine.backtest import evaluate, run_backtest
from engine.cleaning import clean, clean_new_months, to_wide_with_total, validate
from engine.features import load_macro, macro_features
from engine.intervals import add_ranges, band_sigmas
from engine.models import ALL_MODELS, SeasonalNaive
from engine.reconcile import coherence_error, reconcile

HORIZON = 12
RECONCILIATION = "wls_struct"
COHERENCE_TOLERANCE = 1e-4          # 0.01%


class PipelineError(Exception):
    pass


def run_pipeline(long, currency="NGN", macro=None, models=ALL_MODELS, log=print):
    """long: cleaned table [month, department, revenue]. Returns a dict of results."""
    t_start = time.perf_counter()
    Y = to_wide_with_total(long)
    series = list(Y.columns)
    macro = load_macro() if macro is None else macro
    exog, warnings = macro_features(Y.index, currency, macro)
    log(f"Training on {len(Y)} months x {len(series)} series ({Y.index[0]:%b %Y} - {Y.index[-1]:%b %Y})")

    # backtesting and selection (FR7)
    t0 = time.perf_counter()
    bt = run_backtest(Y, exog, models, log=log)
    ev = evaluate(bt, series)
    t_backtest = time.perf_counter() - t0
    if len(bt["folds"]) < 3:
        warnings.append(f"Only {len(bt['folds'])} backtest origin(s) were possible with {len(Y)} months "
                        "(3 need at least 60 months).")

    # final forecasts: refit the selected models on all data (FR8)
    t0 = time.perf_counter()
    by_name = {M.name: M for M in models}
    base = {}
    for name in sorted(set(ev["selected"].values())):
        pred = by_name[name]().fit(Y, exog).predict(HORIZON)
        for s in series:
            if ev["selected"][s] == name:
                base[s] = pred[s]
    base = pd.DataFrame(base)[series]
    # if a selected model fails on the full data, fall back to the baseline (reported)
    for s in series:
        if base[s].isna().any() or (base[s] <= 0).any():
            warnings.append(f"{ev['selected'][s]} could not forecast '{s}' on the full data; "
                            "the seasonal naive forecast was used instead.")
            base[s] = SeasonalNaive().fit(Y).predict(HORIZON)[s]
            ev["selected"][s] = SeasonalNaive.name

    rec = reconcile(base, RECONCILIATION)
    coh = coherence_error(rec)
    if coh > COHERENCE_TOLERANCE:
        raise PipelineError(f"Reconciled forecasts are not coherent (gap {coh:.6%}).")
    if (rec <= 0).any().any():
        raise PipelineError("Reconciliation produced a zero or negative forecast.")

    sigmas = band_sigmas(ev["log_errors"])
    fc = add_ranges(rec, sigmas)
    fc["base_forecast"] = [base.at[m, s] for m, s in zip(fc["month"], fc["series"])]
    fc["model"] = fc["series"].map(ev["selected"])
    t_final = time.perf_counter() - t0
    total_time = time.perf_counter() - t_start
    log(f"Finished in {total_time:.1f} s (backtest {t_backtest:.1f} s, final fit {t_final:.1f} s)")
    return {
        "Y": Y, "series": series, "forecasts": fc, "selected": ev["selected"],
        "selection": ev["selection"], "metrics": ev["metrics"], "reconciliation": ev["reconciliation"],
        "sigmas": sigmas, "warnings": warnings, "coherence_error": coh,
        "reconciliation_method": RECONCILIATION, "n_origins": len(bt["folds"]),
        "timings": {"total_s": total_time, "backtest_s": t_backtest, "final_s": t_final,
                    "per_model_backtest_s": bt["timings"]},
    }


# ---- temporal views -----------------------------------------------------------

def temporal_view(Y, forecasts, period="M"):
    """Monthly, quarterly ('Q') or annual ('A') view of forecasts for every series.

    Quarterly and annual values are sums of the reconciled monthly values. A period that
    is partly in the past also includes the actual revenue of its completed months and is
    labelled "projection". A period only partly covered by the forecast is "incomplete".
    Note: lower/upper are sums of the monthly limits (a simple, wider-than-80% range).
    """
    fc = forecasts.copy()
    if period == "M":
        out = fc[["month", "series", "forecast", "lower", "upper"]].copy()
        out["period"] = out["month"].dt.strftime("%Y-%m")
        out["actual_part"] = 0.0
        out["status"] = "forecast"
        out["months"] = 1
        return out[["period", "series", "actual_part", "forecast", "lower", "upper", "status", "months"]]

    freq, length = ("Q", 3) if period == "Q" else ("Y", 12)
    label = (lambda p: f"{p.year}-Q{p.quarter}") if period == "Q" else (lambda p: str(p.year))
    fc["p"] = fc["month"].dt.to_period(freq)
    hist = Y.stack().rename("value").reset_index()
    hist.columns = ["month", "series", "value"]
    hist["p"] = hist["month"].dt.to_period(freq)
    rows = []
    for (p, s), g in fc.groupby(["p", "series"], sort=True):
        past = hist[(hist["p"] == p) & (hist["series"] == s)]["value"]
        actual = float(past.sum())
        n_months = len(g) + len(past)
        status = "incomplete" if n_months < length else ("projection" if len(past) else "forecast")
        rows.append({"period": label(p), "series": s, "actual_part": actual,
                     "forecast": actual + g["forecast"].sum(), "lower": actual + g["lower"].sum(),
                     "upper": actual + g["upper"].sum(), "status": status, "months": n_months})
    return pd.DataFrame(rows)


# ---- monitoring of new data (FR15, FR16) ---------------------------------------

class AppendError(Exception):
    def __init__(self, messages, existing_months=None):
        super().__init__("; ".join(messages))
        self.messages = messages
        self.existing_months = existing_months or []


def append_new_months(history, new_df, replace=False):
    """Validate and clean new months and add them to an existing dataset.

    history : long table [month, department, revenue] of the existing dataset
    new_df  : the uploaded table with the new months (template format)
    replace : True only if the user has confirmed replacing months that already exist
    Returns (combined long table, cleaned new rows, cleaning report). Raises AppendError.
    """
    v = validate(new_df, min_months=1)
    if not v.ok:
        raise AppendError(v.errors)
    new = v.data
    known = set(history["department"])
    unknown = sorted(set(new["department"]) - known)
    if unknown:
        raise AppendError([f"Department(s) not in this dataset: {', '.join(unknown)}. "
                           f"Expected: {', '.join(sorted(known))}."])
    for m, g in new.groupby("month"):
        absent = sorted(known - set(g["department"]))
        if absent:
            raise AppendError([f"{m:%b %Y} has no row for: {', '.join(absent)}."])
    existing = sorted(set(new["month"]) & set(history["month"]))
    if existing and not replace:
        raise AppendError([f"{len(existing)} month(s) already exist in this dataset "
                           f"({existing[0]:%b %Y} - {existing[-1]:%b %Y}). Confirm to replace them."],
                          existing_months=existing)
    hist = history[~history["month"].isin(existing)]
    if new["month"].min() < hist["month"].max() and not existing:
        raise AppendError(["New months must come after the last month of the dataset, "
                           "unless they replace existing months."])
    cleaned, report = clean_new_months(hist, new)
    report["replaced_months"] = [m.strftime("%Y-%m") for m in existing]
    combined = pd.concat([hist, cleaned], ignore_index=True).sort_values(["month", "department"])
    return combined.reset_index(drop=True), cleaned, report


def compute_alerts(new_rows, previous_forecasts):
    """Compare each new actual with the forecast of the previous active run (FR16).

    new_rows           : cleaned new months [month, department, revenue]
    previous_forecasts : forecasts of the previous active run [month, series, forecast, lower, upper]
    Returns a list of alerts (actual outside the 80% range).
    """
    wide = new_rows.pivot(index="month", columns="department", values="revenue")
    wide.insert(0, TOTAL, wide.sum(axis=1))
    actual = wide.stack().rename("actual").reset_index()
    actual.columns = ["month", "series", "actual"]
    merged = actual.merge(previous_forecasts[["month", "series", "forecast", "lower", "upper"]],
                          on=["month", "series"], how="inner")
    alerts = []
    for r in merged.itertuples(index=False):
        if r.actual > r.upper or r.actual < r.lower:
            alerts.append({"series": r.series, "month": r.month, "actual": float(r.actual),
                           "forecast": float(r.forecast), "lower": float(r.lower), "upper": float(r.upper),
                           "pct_diff": float(100 * (r.actual - r.forecast) / r.forecast),
                           "direction": "above" if r.actual > r.upper else "below"})
    return alerts, len(merged)


# ---- command line ---------------------------------------------------------------

def load_and_clean(path):
    v = validate(pd.read_csv(path))
    if not v.ok:
        raise PipelineError(" ".join(v.errors))
    return clean(v.data, v.has_payer)


def main():
    ap = argparse.ArgumentParser(description="Run the forecasting pipeline on one upload file.")
    ap.add_argument("file")
    ap.add_argument("--currency", default="NGN")
    args = ap.parse_args()
    long, report = load_and_clean(args.file)
    print(f"Cleaning: {report['duplicates_removed']} duplicates, {report['values_filled']} values filled, "
          f"{report['outliers_replaced']} outliers replaced")
    res = run_pipeline(long, args.currency)
    print(res["selection"].to_string(index=False))
    for w in res["warnings"]:
        print("WARNING:", w)
    t = res["timings"]
    print(f"Total time {t['total_s']:.1f} s; per model in backtest: "
          + ", ".join(f"{k} {v:.1f} s" for k, v in t["per_model_backtest_s"].items()))


if __name__ == "__main__":
    main()
