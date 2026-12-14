"""
Build a monthly official Naira/US$ exchange-rate series, Jan 2016 - Dec 2025.

Sources (CBN):
  - cbn_databank_monthly.csv  (CBN Statistics Database export)
      * "Naira to USD, interbank IFEM, monthly average"   -> Jan 2016 - Mar 2017
      * "Naira to USD, I&E (NAFEX), monthly average"      -> Apr 2017 - Mar 2025
  - NFEM_Rates_Data.xlsx (CBN daily NFEM rates, Dec 2024 - Dec 2026)
      * monthly mean of the daily weighted-average rate    -> Apr 2025 - Dec 2025
The official window changed over time (IFEM -> I&E/NAFEX -> NFEM), so the
series is spliced in that order. Output: data/processed/nigeria_fx_monthly.csv
"""
import os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw", "macro")
OUT = os.path.join(ROOT, "data", "processed", "nigeria_fx_monthly.csv")

db = pd.read_csv(os.path.join(RAW, "cbn_databank_monthly.csv"), low_memory=False)
month_cols = db.columns[9:]


def series(name):
    row = db[db["Name of Series"] == name].iloc[0]
    s = pd.to_numeric(row[month_cols], errors="coerce")
    s.index = pd.to_datetime(month_cols, format="%b-%y")
    return s.dropna()


ifem = series("Naira to USD, interbank IFEM, monthly average")
nafex = series("Naira to USD, I&E (NAFEX), monthly average")

nfem = pd.read_excel(os.path.join(RAW, "NFEM_Rates_Data.xlsx"))
nfem["date"] = pd.to_datetime(nfem["ratedate"], format="%B-%d-%Y")
nfem_m = nfem.groupby(nfem["date"].dt.to_period("M"))["weightedAvgRate"].mean()
nfem_m.index = nfem_m.index.to_timestamp()

idx = pd.date_range("2016-01-01", "2025-12-01", freq="MS")
fx = pd.Series(index=idx, dtype=float)
src = pd.Series(index=idx, dtype=object)
for d in idx:
    if d < pd.Timestamp("2017-04-01") and d in ifem.index:
        fx[d], src[d] = ifem[d], "CBN IFEM monthly average"
    elif d <= pd.Timestamp("2025-03-01") and d in nafex.index:
        fx[d], src[d] = nafex[d], "CBN I&E/NAFEX monthly average"
    elif d in nfem_m.index:
        fx[d], src[d] = nfem_m[d], "CBN NFEM (mean of daily weighted-average rate)"

missing = fx[fx.isna()].index.strftime("%b %Y").tolist()
fx = fx.interpolate()
out = pd.DataFrame({"date": idx.strftime("%Y-%m-%d"), "usd_ngn": fx.round(2).values,
                    "source": src.values, "imputed": [d.strftime("%b %Y") in missing for d in idx]})
out.to_csv(OUT, index=False)
overlap = pd.concat([nafex["2025-01":"2025-03"], nfem_m["2025-01":"2025-03"]], axis=1)
print("Missing months filled:", missing or "none")
print("NAFEX vs NFEM overlap check (Jan-Mar 2025):\n", overlap.round(2))
print(out.iloc[[0, 14, 15, 90, 110, 119]].to_string(index=False))
