"""80% forecast ranges (Section 2.2.8).

For each series, the selected model's backtest errors on the log scale,
e = log(actual) - log(forecast), are grouped into horizon bands 1-3, 4-6 and 7-12 months.
sigma_band = RMSE of the errors in the band, and

    lower = forecast * exp(-1.2816 * sigma_band)
    upper = forecast * exp(+1.2816 * sigma_band)

1.2816 is the 90th percentile of the standard normal distribution, so 80% of a normal
error distribution lies between the two limits.
"""

import numpy as np
import pandas as pd

Z80 = 1.2816
BANDS = [(1, 3), (4, 6), (7, 12)]


def band_of(h):
    for i, (a, b) in enumerate(BANDS):
        if a <= h <= b:
            return i
    return len(BANDS) - 1


def band_sigmas(log_errors):
    """log_errors: DataFrame with columns [series, h, error]. Returns {series: [s1, s2, s3]}."""
    out = {}
    for series, g in log_errors.groupby("series"):
        out[series] = [float(np.sqrt(np.mean(g.loc[g["h"].between(a, b), "error"] ** 2))) for a, b in BANDS]
    return out


def add_ranges(forecast, sigmas):
    """forecast: DataFrame months x series (reconciled). Returns long DataFrame
    [month, series, h, forecast, lower, upper]."""
    rows = []
    for col in forecast.columns:
        for h, (month, value) in enumerate(forecast[col].items(), start=1):
            s = sigmas[col][band_of(h)]
            rows.append({"month": month, "series": col, "h": h, "forecast": value,
                         "lower": value * np.exp(-Z80 * s), "upper": value * np.exp(Z80 * s)})
    return pd.DataFrame(rows)
