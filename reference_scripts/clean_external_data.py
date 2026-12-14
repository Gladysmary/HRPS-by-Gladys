"""
Clean external Nigerian data used to calibrate the synthetic dataset
====================================================================
Inputs  (put them in ./raw_external/):
  - NBS CPI workbooks: cpi_1NewNov_2024.xlsx, cpi_1NewDec2024.xlsx (base Nov 2009 = 100)
                       cpi_1New_Mar25.xlsx, cpi_1New_Apr25.xlsx, cpi_1New_June25.xlsx,
                       cpi_1New_December2025.xlsx (base 2024 = 100)
  - World Bank: API_SH.XPD.OOPC.CH.ZS_DS2_en_csv_v2_*.csv  (out-of-pocket % of health spending)
Outputs (./data/):
  - nigeria_inflation_monthly.csv   monthly headline inflation, Jan 2016 - Dec 2025
  - nigeria_inflation_annual.csv    annual average inflation
  - nigeria_oop_share_annual.csv    out-of-pocket share, 2000 - 2025
  - cleaning_log.txt                every cleaning action and its effect
Run: python clean_external_data.py
"""
import glob
import os
import re
import datetime as dt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw_external")
OUT = os.path.join(HERE, "data")
os.makedirs(OUT, exist_ok=True)
log = []

MONTHS = {m.lower(): i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


def parse_month(v):
    """Month cells come in 3 forms: 'January', 'Feb', 'June', or an Excel date
    (Jan 2025 was typed so that Excel stored it as 12 Jan 2025)."""
    if isinstance(v, (dt.datetime, pd.Timestamp)):
        return v.month
    if isinstance(v, str):
        return MONTHS.get(v.strip().lower()[:3])
    return None


def read_cpi_table1(path):
    """Table1 layout: col0 = year (only on first month of each year, merged cells),
    col1 = month, col2 = All-items index, col5 = year-on-year change (%)."""
    t = pd.read_excel(path, sheet_name="Table1", header=None)
    base = "2024=100" if "2024" in str(t.iloc[1, 0]) else "Nov2009=100"
    body = t.iloc[5:, [0, 1, 2, 5]].copy()
    body.columns = ["year", "month", "cpi_index", "inflation_yoy_pct"]
    body["year"] = pd.to_numeric(body["year"], errors="coerce")
    body["month"] = body["month"].map(parse_month)
    body = body.dropna(subset=["month", "cpi_index"])                      # drop notes / blank rows
    # Infer the year from the month sequence: a new year starts whenever the month
    # goes back to January. (NBS left the year label off the Jan-2024 row, so a
    # simple forward-fill would wrongly label all of 2024 as 2023.)
    years, y, prev = [], None, None
    for given, m in zip(body["year"], body["month"]):
        if pd.notna(given):
            if y is not None and int(given) != y + (1 if m == 1 and prev == 12 else 0):
                log.append(f"[CPI] WARNING {os.path.basename(path)}: year label {int(given)} "
                           f"conflicts with sequence")
            y = int(given)
        elif m == 1 and prev == 12:
            y += 1
            log.append(f"[CPI] {os.path.basename(path)}: missing year label on a January row "
                       f"-> inferred {y} from the month sequence.")
        years.append(y)
        prev = m
    body["year"] = years
    body["year"] = body["year"].astype(int)
    body["month"] = body["month"].astype(int)
    body["base"] = base
    body["release"] = os.path.basename(path)
    return body


# ---------------------------------------------------------------- CPI
files = sorted(glob.glob(os.path.join(RAW, "*cpi*.xlsx")))
frames = [read_cpi_table1(f) for f in files]
cpi = pd.concat(frames, ignore_index=True)
log.append(f"[CPI] Read Table1 from {len(files)} NBS workbooks -> {len(cpi)} rows (with overlaps).")
log.append("[CPI] Year only appears on each January row (merged cells), so the year was rebuilt "
           "from the month sequence and checked against every printed year label.")
log.append("[CPI] Standardised month labels ('January', 'Feb', 'June', and an Excel date 2025-01-12 "
           "that actually means January 2025) to month numbers 1-12.")

# Release order: later release wins if the same month appears in several files
release_rank = {"cpi_1NewNov_2024": 1, "cpi_1NewDec2024": 2, "cpi_1New_Mar25": 3,
                "cpi_1New_Apr25": 4, "cpi_1New_June25": 5,
                "cpi_1New_December2025": 6}
cpi["rank"] = cpi["release"].map(lambda r: next((v for k, v in release_rank.items() if k in r), 0))
before = len(cpi)
dups = cpi.duplicated(["year", "month"], keep=False)
revised = (cpi[dups].groupby(["year", "month"])["inflation_yoy_pct"].nunique() > 1).sum()
cpi = cpi.sort_values("rank").drop_duplicates(["year", "month"], keep="last")
log.append(f"[CPI] Removed {before - len(cpi)} overlapping rows (Nov-2024 file repeats Dec-2024 file; "
           f"Mar/Apr-2025 files repeat June-2025 file). Kept the latest release. "
           f"Months with different values between releases (revisions): {revised}.")
if revised:
    log.append("[CPI] Revisions explained: the Dec-2025 NBS report re-referenced the 2024 CPI "
               "(average of 2024 = 100 instead of Dec 2024 = 100, per IMF CPI Manual s.9.125) and "
               "officially revised the Jan-Nov 2025 year-on-year rates. The revised rates are used.")

cpi["date"] = pd.to_datetime(dict(year=cpi.year, month=cpi.month, day=1))
cpi = cpi.sort_values("date")
cpi = cpi[(cpi.date >= "2016-01-01")]
log.append("[CPI] Kept Jan 2016 onward (the period of the revenue dataset).")
log.append("[CPI] Base change: NBS rebased the CPI from Nov 2009 = 100 to 2024 = 100 in Jan 2025. "
           "Index LEVELS from the two bases cannot be joined directly, so the cleaned series uses the "
           "year-on-year inflation RATE, which NBS publishes on each base. Month-on-month change "
           "for Jan 2025 is distorted by the rebasing and is not used.")

full = pd.DataFrame({"date": pd.date_range("2016-01-01", "2025-12-01", freq="MS")})
inf = full.merge(cpi[["date", "inflation_yoy_pct", "cpi_index", "base"]], on="date", how="left")
missing = inf[inf.inflation_yoy_pct.isna()].date.dt.strftime("%b %Y").tolist()
inf["imputed"] = inf.inflation_yoy_pct.isna()
inf["inflation_yoy_pct"] = inf["inflation_yoy_pct"].ffill()
inf["base"] = inf["base"].ffill()
if missing:
    log.append(f"[CPI] Missing months: {len(missing)} ({', '.join(missing)}). Filled by carrying "
               "forward the last published value and flagged imputed=True.")
else:
    log.append("[CPI] Gap check: all 120 months from Jan 2016 to Dec 2025 present; nothing imputed.")
inf["year"] = inf.date.dt.year
inf["month"] = inf.date.dt.month
inf["inflation_yoy_pct"] = inf["inflation_yoy_pct"].round(2)
inf[["date", "year", "month", "inflation_yoy_pct", "cpi_index", "base", "imputed"]].to_csv(
    os.path.join(OUT, "nigeria_inflation_monthly.csv"), index=False)

annual = inf.groupby("year").agg(inflation_avg_pct=("inflation_yoy_pct", "mean"),
                                 months_imputed=("imputed", "sum")).round(2).reset_index()
annual.to_csv(os.path.join(OUT, "nigeria_inflation_annual.csv"), index=False)
log.append("[CPI] Annual average inflation = mean of the 12 monthly year-on-year rates.")

# ---------------------------------------------------------------- World Bank OOP
wb_file = [f for f in glob.glob(os.path.join(RAW, "API_SH.XPD.OOPC*.csv")) if "Metadata" not in f][0]
wb = pd.read_csv(wb_file, skiprows=4)
log.append(f"[WB] Read World Bank file: {len(wb)} countries/regions; skipped 4 header lines.")
ng = wb[wb["Country Code"] == "NGA"]
year_cols = [c for c in wb.columns if re.fullmatch(r"\d{4}", str(c))]
oop = ng[year_cols].T.reset_index()
oop.columns = ["year", "oop_share_pct"]
oop["year"] = oop["year"].astype(int)
oop = oop.dropna()
log.append(f"[WB] Kept Nigeria only (code NGA); reshaped wide years to rows; dropped empty years "
           f"-> {oop.year.min()}-{oop.year.max()} ({len(oop)} values).")
last = oop.iloc[-1]
ext = pd.DataFrame({"year": range(int(last.year) + 1, 2026), "oop_share_pct": last.oop_share_pct})
oop["imputed"] = False
ext["imputed"] = True
oop = pd.concat([oop, ext], ignore_index=True)
oop["oop_share_pct"] = oop["oop_share_pct"].round(2)
oop.to_csv(os.path.join(OUT, "nigeria_oop_share_annual.csv"), index=False)
log.append(f"[WB] No data after {int(last.year)}: carried {last.oop_share_pct:.2f}% forward to 2025, flagged imputed.")

with open(os.path.join(OUT, "cleaning_log.txt"), "w") as f:
    f.write("\n".join(log) + "\n")
print("\n".join(log))
print(annual.to_string(index=False))
