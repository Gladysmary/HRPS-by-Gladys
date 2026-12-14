"""Exogenous (macro) data and the feature table for the global machine learning models.

Each row of the feature table describes what was known at a forecast origin t for one
series, and the target is the change in log revenue h months later (direct strategy):

    target = log(y[t+h]) - log(y[t])

Features (Section 2.2.6 / build prompt):
    d1, d2, d3, d12   lag changes: log y[t] - log y[t-k]
    seas              log y[t+h-12] - log y[t]   (same target month one year earlier)
    roll3, roll12     log(mean of last 3 / 12 months) - log y[t]
    tmonth, tsin, tcos  calendar month of the target, and its sine/cosine
    h                 horizon (1..12)
    sid               series ID (integer code)
    infl, fx12        inflation and 12-month log change of the exchange rate AT THE ORIGIN only
                      (never future values, which would leak information)
"""

from pathlib import Path

import numpy as np
import pandas as pd

MACRO_DIR = Path(__file__).resolve().parents[1] / "data" / "macro"
FEATURES = ["d1", "d2", "d3", "d12", "seas", "roll3", "roll12", "tmonth", "tsin", "tcos", "h", "sid"]
MACRO_FEATURES = ["infl", "fx12"]


def load_macro(macro_dir=MACRO_DIR):
    """Read the cleaned NBS inflation and CBN exchange-rate files (already clean; not re-cleaned)."""
    infl = pd.read_csv(Path(macro_dir) / "nigeria_inflation_monthly.csv", parse_dates=["date"])
    fx = pd.read_csv(Path(macro_dir) / "nigeria_fx_monthly.csv", parse_dates=["date"])
    macro = pd.DataFrame({"inflation": infl.set_index("date")["inflation_yoy_pct"],
                          "usd_ngn": fx.set_index("date")["usd_ngn"]}).sort_index()
    return macro


def macro_features(months, currency, macro):
    """Return (DataFrame [infl, fx12] indexed by month, or None, list of warnings).

    - Currency other than NGN: the Nigerian macro features are dropped.
    - Months after the end of the macro files: the last value is carried forward (warning).
    - Months before the start of the macro files: the first value is carried back (warning).
    """
    warnings = []
    if str(currency).upper() != "NGN":
        warnings.append(f"Currency is {currency}: Nigerian inflation and exchange-rate features were not used.")
        return None, warnings
    months = pd.DatetimeIndex(months)
    start = min(months.min() - pd.DateOffset(months=12), macro.index.min())
    full_idx = pd.date_range(start, max(months.max(), macro.index.max()), freq="MS")
    m = macro.reindex(full_idx)
    after = months[months > macro.index.max()]
    before = months[months < macro.index.min()]
    if len(after):
        warnings.append(f"Inflation and exchange-rate data end in {macro.index.max():%b %Y}; the last value "
                        f"was carried forward for {len(after)} month(s) ({after.min():%b %Y} to {after.max():%b %Y}).")
    if len(before):
        warnings.append(f"Inflation and exchange-rate data start in {macro.index.min():%b %Y}; the first value "
                        f"was used for {len(before)} earlier month(s).")
    m = m.ffill().bfill()
    out = pd.DataFrame({"infl": m["inflation"],
                        "fx12": np.log(m["usd_ngn"]) - np.log(m["usd_ngn"].shift(12))}).bfill()
    return out.reindex(months), warnings


def build_rows(Y, exog=None, horizon=12, origin=None):
    """Build the feature table.

    Y       : wide DataFrame, months x series, revenue (> 0)
    exog    : output of macro_features (or None)
    origin  : None  -> training rows: every origin t >= 12 whose target t+h is inside Y
              "last" -> prediction rows: origin = last month of Y, h = 1..horizon
    Returns (X DataFrame, target array or None, row info DataFrame [series, origin_idx, h]).
    """
    ly = np.log(Y.values)                     # months x series
    n, k = ly.shape
    months = Y.index
    frames = []
    for j in range(k):
        s = ly[:, j]
        y = Y.values[:, j]
        for h in range(1, horizon + 1):
            if origin == "last":
                t = np.array([n - 1])
            else:
                t = np.arange(12, n - h)       # origin needs 12 months of history; target inside data
            if len(t) == 0:
                continue
            roll3 = np.array([y[i - 2:i + 1].mean() for i in t])
            roll12 = np.array([y[i - 11:i + 1].mean() for i in t])
            tmonth = ((months[t].month.values - 1 + h) % 12) + 1
            f = pd.DataFrame({
                "d1": s[t] - s[t - 1], "d2": s[t] - s[t - 2], "d3": s[t] - s[t - 3], "d12": s[t] - s[t - 12],
                "seas": s[t + h - 12] - s[t],
                "roll3": np.log(roll3) - s[t], "roll12": np.log(roll12) - s[t],
                "tmonth": tmonth, "tsin": np.sin(2 * np.pi * tmonth / 12), "tcos": np.cos(2 * np.pi * tmonth / 12),
                "h": h, "sid": j,
                "_series": Y.columns[j], "_t": t,
            })
            if exog is not None:
                f["infl"] = exog["infl"].values[t]
                f["fx12"] = exog["fx12"].values[t]
            if origin != "last":
                f["_target"] = s[t + h] - s[t]
            frames.append(f)
    table = pd.concat(frames, ignore_index=True)
    cols = FEATURES + (MACRO_FEATURES if exog is not None else [])
    target = table["_target"].values if origin != "last" else None
    return table[cols], target, table[["_series", "_t", "h"]]
