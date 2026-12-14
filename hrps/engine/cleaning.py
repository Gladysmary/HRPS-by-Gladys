"""Validation (FR4) and cleaning (FR5) of uploaded revenue files.

Public functions
    validate(df, min_months=36)        -> ValidationResult (standardised data or error messages)
    clean(df)                          -> (monthly department revenue, cleaning report)
    clean_new_months(history, new_df)  -> cleaning of appended months, using the stored history

Cleaning steps (Section 3.3.3 / build prompt), in order:
    1. remove exact duplicate rows
    2. aggregate to month x series (series = department x payer type when payer_type is
       given, otherwise department; see deviation D1 in CHAPTER4_NOTES.md)
    3. insert missing months
    4. fill gaps by linear interpolation on log revenue
    5. detect outliers: robust z-score > 4 AND more than 2.5x above/below the local median;
       values <= 0 are also errors
    6. replace each error with the local median
In the code, steps 5-6 run before step 4 and only on observed values, so that a gap next
to an error is not filled from the error (deviation D2 in CHAPTER4_NOTES.md).
Finally payer types are summed to month x department.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from engine import TOTAL

# ---- settings ---------------------------------------------------------------
MIN_MONTHS = 36
MAX_ROWS = 200_000          # reject files that are too long (security)
MAX_COLUMNS = 30            # reject files that are too wide (security)
WINDOW = 13                 # centred rolling-median window (6 months either side)
Z_LIMIT = 4.0               # robust z-score limit
RATIO_LIMIT = 2.5           # "more than 2.5 times above or below the local median"

# Accepted column names (lower case). The first name is the template name.
ALIASES = {
    "date": ["date", "month", "period", "month_date", "year_month"],
    "department": ["department", "dept", "department_name", "unit", "service", "revenue_centre", "revenue_center"],
    "revenue": ["revenue", "revenue_ngn", "revenue_usd", "amount", "value", "total_revenue"],
    "payer_type": ["payer_type", "payer", "payer_category", "payment_type"],
}
TEMPLATE_HELP = ("Expected columns: date, department, revenue (payer_type optional). "
                 "Example row: 2025-01-01, Pharmacy, 38542000, Out-of-pocket")


@dataclass
class ValidationResult:
    ok: bool
    data: pd.DataFrame | None = None        # columns: month (Timestamp, 1st of month), department, revenue[, payer_type]
    errors: list = field(default_factory=list)
    has_payer: bool = False


def _rows(mask, limit=5):
    """Spreadsheet row numbers (header = row 1) of the first few True values."""
    idx = np.flatnonzero(np.asarray(mask)) + 2
    text = ", ".join(str(i) for i in idx[:limit])
    return text + (f" and {len(idx) - limit} more" if len(idx) > limit else "")


def validate(df, min_months=MIN_MONTHS):
    """Check an uploaded table (FR4). Returns ValidationResult with clear error messages."""
    errors = []
    if len(df) > MAX_ROWS:
        return ValidationResult(False, errors=[f"The file has {len(df):,} rows; the limit is {MAX_ROWS:,}."])
    if df.shape[1] > MAX_COLUMNS:
        return ValidationResult(False, errors=[f"The file has {df.shape[1]} columns; the limit is {MAX_COLUMNS}."])
    if len(df) == 0:
        return ValidationResult(False, errors=["The file has no data rows. " + TEMPLATE_HELP])

    # Map column names (case and spaces ignored) to the template names.
    lookup = {str(c).strip().lower().replace(" ", "_"): c for c in df.columns}
    found = {}
    for name, aliases in ALIASES.items():
        matches = [lookup[a] for a in aliases if a in lookup]
        if len(matches) > 1:
            errors.append(f"More than one column could be '{name}': {', '.join(map(str, matches))}.")
        elif matches:
            found[name] = matches[0]
    missing = [c for c in ("date", "department", "revenue") if c not in found]
    if missing:
        errors.append("Missing required column(s): " + ", ".join(missing) + ". " + TEMPLATE_HELP)
    if errors:
        return ValidationResult(False, errors=errors)

    out = pd.DataFrame()
    # Dates: any recognisable date, converted to the first day of its month.
    raw_dates = df[found["date"]]
    dates = pd.to_datetime(raw_dates.astype(str).str.strip(), errors="coerce", format="mixed")
    bad = dates.isna()
    if bad.any():
        errors.append(f"{int(bad.sum())} date(s) could not be read (rows {_rows(bad)}). "
                      "Use a date such as 2025-01-01.")
    out["month"] = dates.dt.to_period("M").dt.to_timestamp()

    # Department: non-empty text.
    dept = df[found["department"]].astype("string").str.strip()
    bad = dept.isna() | (dept == "")
    if bad.any():
        errors.append(f"{int(bad.sum())} row(s) have no department (rows {_rows(bad)}).")
    if (dept.str.lower() == TOTAL.lower()).any():
        errors.append(f"'{TOTAL}' is reserved for the sum of all departments; rename that department.")
    out["department"] = dept

    # Revenue: numbers only. Empty cells are allowed (they are filled by cleaning);
    # thousands separators are accepted, currency signs and text are not.
    rev_text = df[found["revenue"]].astype("string").str.strip().str.replace(",", "", regex=False)
    empty = rev_text.isna() | (rev_text == "")
    revenue = pd.to_numeric(rev_text.where(~empty), errors="coerce")
    bad = revenue.isna() & ~empty
    if bad.any():
        errors.append(f"{int(bad.sum())} revenue value(s) are not numbers (rows {_rows(bad)}). "
                      "Enter revenue as a plain number without a currency sign.")
    out["revenue"] = revenue.astype(float)

    has_payer = "payer_type" in found
    if has_payer:
        out["payer_type"] = df[found["payer_type"]].astype("string").str.strip().fillna("Unspecified")

    if not errors:
        n_months = out["month"].nunique()
        if n_months < min_months:
            errors.append(f"The file covers only {n_months} month(s); at least {min_months} are needed "
                          "so that yearly patterns can be learned and tested.")
        if out["revenue"].isna().all():
            errors.append("The revenue column is empty.")
    if errors:
        return ValidationResult(False, errors=errors)
    return ValidationResult(True, data=out.reset_index(drop=True), has_payer=has_payer)


# ---- cleaning ---------------------------------------------------------------

def _local_median_log(log_y):
    """Centred rolling median of log revenue (ignores missing values)."""
    return log_y.rolling(WINDOW, center=True, min_periods=WINDOW // 2 + 1).median()


def detect_outliers(y, check=None):
    """Steps 5 and 6 for one series.

    y      : pd.Series of revenue indexed by month (missing values are allowed and ignored)
    check  : optional boolean Series; only these months may be flagged (used when
             appending new months, so the stored history is never changed)
    Returns (cleaned series, list of (month, old, new, reason)).
    """
    y = y.astype(float).copy()
    check = pd.Series(True, index=y.index) if check is None else check
    log_y = np.log(y.where(y > 0))                 # values <= 0 cannot be logged
    local_med = _local_median_log(log_y)
    dev = log_y - local_med                        # log deviation from the local median
    mad = (dev - dev.median()).abs().median()
    z = (dev - dev.median()) / (1.4826 * mad) if mad > 0 else dev * 0
    ratio_far = dev.abs() > np.log(RATIO_LIMIT)    # more than 2.5x above or below
    is_error = check & y.notna() & (((z.abs() > Z_LIMIT) & ratio_far) | (y <= 0))
    changes = []
    for m in y.index[is_error]:
        new = float(np.exp(local_med[m])) if pd.notna(local_med[m]) else float(y[y > 0].median())
        reason = "value is zero or negative" if y[m] <= 0 else (
            f"robust z = {z[m]:.1f}, {np.exp(abs(dev[m])):.1f}x {'above' if dev[m] > 0 else 'below'} local median")
        changes.append((m, float(y[m]), new, reason))
        y[m] = new
    return y, changes


def _fill_gaps(y):
    """Step 4: linear interpolation of log revenue. Gaps at the very start or end
    (no value on one side) take the nearest available value."""
    log_y = np.log(y.where(y > 0))
    filled = log_y.interpolate(method="linear", limit_area="inside")
    filled = filled.ffill().bfill()
    out = y.copy()
    gap = y.isna()
    out[gap] = np.exp(filled[gap])
    return out, gap


def clean(data, has_payer=None):
    """Clean a validated table. Returns (monthly long table [month, department, revenue], report)."""
    df = data.copy()
    has_payer = ("payer_type" in df.columns) if has_payer is None else has_payer
    report = {"rows_in": int(len(df)), "level": "department x payer type" if has_payer else "department",
              "duplicates_removed": 0, "months_inserted": 0, "values_filled": 0,
              "outliers_replaced": 0, "nonpositive_replaced": 0, "changes": []}

    # 1. exact duplicate rows
    dup = df.duplicated()
    report["duplicates_removed"] = int(dup.sum())
    df = df[~dup]

    # 2. aggregate to month x series (min_count=1 keeps an all-missing cell missing)
    keys = ["department", "payer_type"] if has_payer else ["department"]
    wide = df.groupby(["month"] + keys)["revenue"].sum(min_count=1).unstack(keys)

    # 3. insert missing months (whole calendar range)
    full = pd.date_range(wide.index.min(), wide.index.max(), freq="MS")
    report["months_inserted"] = int(len(full) - len(wide.index))
    inserted = ~full.isin(wide.index)
    wide = wide.reindex(full)

    for col in wide.columns:
        label = col if isinstance(col, tuple) else (col,)
        dept, payer = label[0], (label[1] if has_payer else None)
        # 5-6. outliers, checked on the observed values only (deviation D2: gaps are
        # filled after errors are corrected, so a filled value never copies an error)
        y, changes = detect_outliers(wide[col])
        for m, old, new, reason in changes:
            key = "nonpositive_replaced" if old <= 0 else "outliers_replaced"
            report[key] += 1
            report["changes"].append({"month": m.strftime("%Y-%m"), "department": dept, "payer_type": payer,
                                      "action": "outlier replaced with local median", "reason": reason,
                                      "old": round(old, 2), "new": round(new, 2)})
        # 4. fill gaps by linear interpolation on log revenue
        y, gap = _fill_gaps(y)
        for m in y.index[gap]:
            action = "month inserted and filled" if inserted[full.get_loc(m)] else "missing value filled"
            report["changes"].append({"month": m.strftime("%Y-%m"), "department": dept, "payer_type": payer,
                                      "action": action, "old": None, "new": round(float(y[m]), 2)})
        report["values_filled"] += int(gap.sum())
        wide[col] = y

    # sum payer types to month x department
    if has_payer:
        wide = wide.T.groupby(level="department").sum().T
    long = wide.rename_axis("month").reset_index().melt(id_vars="month", var_name="department", value_name="revenue")
    long = long.sort_values(["month", "department"]).reset_index(drop=True)
    report["months"] = int(long["month"].nunique())
    report["departments"] = sorted(long["department"].unique().tolist())
    report["first_month"] = long["month"].min().strftime("%Y-%m")
    report["last_month"] = long["month"].max().strftime("%Y-%m")
    report["rows_out"] = int(len(long))
    return long, report


def clean_new_months(history, new_data):
    """Clean newly added months (FR15) using the stored history for the rolling median.

    history  : long table [month, department, revenue] of the existing (already clean) dataset
    new_data : validated table of the new rows (month, department, revenue[, payer_type])
    The stored history holds department totals only (Table 3.8), so new rows are checked at
    department level. History values are never changed.
    Returns (long table of the cleaned new months only, report).
    """
    df = new_data.copy()
    report = {"rows_in": int(len(df)), "level": "department (checked against stored history)",
              "duplicates_removed": 0, "months_inserted": 0, "values_filled": 0,
              "outliers_replaced": 0, "nonpositive_replaced": 0, "changes": []}
    dup = df.duplicated()
    report["duplicates_removed"] = int(dup.sum())
    df = df[~dup]
    # A department-month with any missing payer value becomes missing (then filled),
    # so a partly missing month is not silently under-counted.
    new_wide = df.groupby(["month", "department"])["revenue"].agg(
        lambda s: s.sum() if s.notna().all() else np.nan).unstack("department")
    hist_wide = history.pivot(index="month", columns="department", values="revenue")
    new_months = new_wide.index
    full = pd.date_range(hist_wide.index.min(), max(new_months.max(), hist_wide.index.max()), freq="MS")
    report["months_inserted"] = int(sum(m not in new_months and m > hist_wide.index.max() for m in full))
    is_new = pd.Series(full.isin(new_months) | (full > hist_wide.index.max()), index=full)
    combined = hist_wide.reindex(full)
    combined.loc[new_months, new_wide.columns] = new_wide

    for dept in combined.columns:
        y, changes = detect_outliers(combined[dept], check=is_new)
        for m, old, new, reason in changes:
            report["nonpositive_replaced" if old <= 0 else "outliers_replaced"] += 1
            report["changes"].append({"month": m.strftime("%Y-%m"), "department": dept, "payer_type": None,
                                      "action": "outlier replaced with local median", "reason": reason,
                                      "old": round(old, 2), "new": round(new, 2)})
        y, gap = _fill_gaps(y)
        gap &= is_new
        for m in y.index[gap]:
            report["changes"].append({"month": m.strftime("%Y-%m"), "department": dept, "payer_type": None,
                                      "action": "missing value filled", "old": None, "new": round(float(y[m]), 2)})
        report["values_filled"] += int(gap.sum())
        combined[dept] = y
    out = combined[is_new.values].rename_axis("month").reset_index().melt(
        id_vars="month", var_name="department", value_name="revenue")
    out = out.sort_values(["month", "department"]).reset_index(drop=True)
    report["months"] = int(out["month"].nunique())
    report["first_month"] = out["month"].min().strftime("%Y-%m")
    report["last_month"] = out["month"].max().strftime("%Y-%m")
    report["rows_out"] = int(len(out))
    return out, report


def to_wide_with_total(long):
    """Hierarchy: months x [Hospital total, departments...]."""
    wide = long.pivot(index="month", columns="department", values="revenue").sort_index()
    wide = wide[sorted(wide.columns)]
    wide.insert(0, TOTAL, wide.sum(axis=1))
    wide.index = pd.DatetimeIndex(wide.index, freq="MS")
    wide.columns.name = None
    return wide
