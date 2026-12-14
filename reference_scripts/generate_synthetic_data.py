"""
Synthetic Nigerian Hospital Revenue Data Generator
===================================================
Project : Development of a Hospital Revenue Prediction System using Machine Learning
Purpose : Generate realistic MONTHLY revenue data per DEPARTMENT and PAYER TYPE
          for Nigerian hospitals, in Naira, when no public hospital-level data exists.

How it works (revenue = volume x price):
    volume(t)  = base_volume * long-term growth * seasonality * shocks * noise
    price(t)   = base_price  * tariff index (hospital raises prices once a year,
                 passing through part of the previous year's inflation)
    revenue    = volume * price, split across payer types
                 (out-of-pocket, NHIA/HMO, retainership/other)

Every assumption lives in the CONFIG section below so it can be justified in
Chapter 3 and changed easily. Run:  python generate_synthetic_data.py
Outputs go to ./data/
"""

import os
import numpy as np
import pandas as pd

# =============================================================================
# CONFIG - all assumptions in one place
# =============================================================================
SEED = 42                      # fixed seed -> same data every run (reproducible)
START, END = "2016-01-01", "2025-12-01"   # 10 years = 120 months
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# --- Headline inflation: REAL NBS data, cleaned by clean_external_data.py
# (run that script first). Monthly year-on-year rates feed the inflation
# column; annual averages drive the yearly tariff reviews.
_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
_inf_m = pd.read_csv(os.path.join(_DATA, "nigeria_inflation_monthly.csv"), parse_dates=["date"])
INFLATION_MONTHLY = dict(zip(_inf_m["date"], _inf_m["inflation_yoy_pct"]))
INFLATION_ANNUAL = (pd.read_csv(os.path.join(_DATA, "nigeria_inflation_annual.csv"))
                    .set_index("year")["inflation_avg_pct"].to_dict())

# --- National out-of-pocket share: REAL World Bank / WHO data (cleaned).
OOP_NATIONAL = (pd.read_csv(os.path.join(_DATA, "nigeria_oop_share_annual.csv"))
                .set_index("year")["oop_share_pct"].to_dict())

# --- Hospital profiles. Scale anchored loosely on public figures, e.g. OOUTH
# reported ~N1.6bn IGR for Jan-Oct 2024 (~N160m/month).
HOSPITALS = {
    "TH01": dict(name="Synthetic Federal Teaching Hospital", type="Teaching",
                 base_monthly_revenue_2016=45e6, volume_growth=0.025,
                 tariff_passthrough=0.75, strike_exposed=True),
    "FMC01": dict(name="Synthetic Federal Medical Centre", type="FMC",
                  base_monthly_revenue_2016=18e6, volume_growth=0.03,
                  tariff_passthrough=0.70, strike_exposed=True),
    "PVT01": dict(name="Synthetic Private Hospital", type="Private",
                  base_monthly_revenue_2016=7e6, volume_growth=0.05,
                  tariff_passthrough=0.95, strike_exposed=False),
}

# --- Departments: share of revenue, average price per patient-service (2016 N),
# and how strongly each responds to the rainy-season malaria peak.
DEPARTMENTS = {
    #  name                share   price_2016  malaria_sensitivity
    "Pharmacy":           (0.27,   3500,       0.18),
    "Laboratory":         (0.15,   2500,       0.22),
    "Surgery/Theatre":    (0.14,   85000,      0.00),
    "Inpatient/Wards":    (0.12,   15000,      0.15),
    "Maternity/O&G":      (0.10,   30000,      0.03),
    "Outpatient/Consult": (0.08,   1500,       0.20),
    "Radiology/Imaging":  (0.08,   8000,       0.02),
    "Emergency (A&E)":    (0.06,   6000,       0.10),
}

# --- Payer mix. Out-of-pocket share follows the national WHO/World Bank series
# each year, plus a hospital-type offset (assumption). The rest is split between
# NHIA/HMO and retainership/other in a fixed ratio per hospital type.
OOP_OFFSET = {"Teaching": -1.5, "FMC": 0.0, "Private": -9.0}          # percentage points
NON_OOP_SPLIT = {"Teaching": (0.73, 0.27), "FMC": (0.71, 0.29), "Private": (0.47, 0.53)}  # (NHIA/HMO, Other)


def payer_mix(htype, year):
    oop = (OOP_NATIONAL[year] + OOP_OFFSET[htype]) / 100
    nhia, other = NON_OOP_SPLIT[htype]
    return {"Out-of-pocket": oop, "NHIA/HMO": (1 - oop) * nhia, "Retainership/Other": (1 - oop) * other}

# --- Monthly seasonality (multiplier on volume), Jan..Dec
MALARIA_SEASON = np.array([0.0, 0.0, 0.1, 0.3, 0.6, 0.9, 1.0, 1.0, 0.9, 0.7, 0.3, 0.1])  # rainy season peak Jun-Sep
HOLIDAY_DIP    = np.array([0.95, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.90])  # Dec/early Jan travel
ELECTIVE_DIP   = np.array([0.90, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.80])  # surgery slows over holidays
HARMATTAN      = np.array([0.05, 0.04, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.02, 0.05])  # respiratory bump

# --- Shocks: (start, end, volume multiplier, applies_to)
SHOCKS = [
    ("2020-04-01", "2020-05-01", 0.60, "all"),        # COVID-19 lockdown
    ("2020-06-01", "2020-08-01", 0.82, "all"),        # partial recovery
    ("2021-08-01", "2021-10-01", 0.70, "strike"),     # resident doctors' strike (approx.)
    ("2023-06-01", "2023-09-01", 0.92, "all"),        # fuel subsidy removal / FX shock
    ("2024-01-01", "2024-06-01", 0.94, "all"),        # cost-of-living squeeze on OOP demand
]

NOISE_SD = 0.06                # ~6% random monthly variation
NHIA_DISCOUNT = 0.85           # NHIA/HMO tariffs paid below full price
RAW_MISSING_RATE = 0.01        # for the "raw" file: 1% blanks to test data cleaning
RAW_DUPLICATE_ROWS = 15
RAW_OUTLIERS = 6

# =============================================================================
# GENERATOR
# =============================================================================
rng = np.random.default_rng(SEED)
dates = pd.date_range(START, END, freq="MS")


def monthly_inflation(dates):
    """Official NBS monthly year-on-year headline inflation (%)."""
    return np.array([INFLATION_MONTHLY[d] for d in dates])


def tariff_index(dates, passthrough):
    """Hospitals review tariffs every January, passing through part of
    the previous year's inflation. Index = 1.0 in 2016."""
    idx, level = [], 1.0
    for d in dates:
        if d.month == 1 and d.year > dates[0].year:
            level *= 1 + passthrough * INFLATION_ANNUAL[d.year - 1] / 100
        idx.append(level)
    return np.array(idx)


def shock_multiplier(dates, strike_exposed):
    m = np.ones(len(dates))
    for start, end, mult, who in SHOCKS:
        if who == "strike" and not strike_exposed:
            continue
        mask = (dates >= start) & (dates <= end)
        m[mask] *= mult
    return m


rows = []
infl = monthly_inflation(dates)
for hid, h in HOSPITALS.items():
    years_elapsed = np.arange(len(dates)) / 12
    growth = (1 + h["volume_growth"]) ** years_elapsed
    tariff = tariff_index(dates, h["tariff_passthrough"])
    shocks = shock_multiplier(dates, h["strike_exposed"])
    mix_by_month = [payer_mix(h["type"], d.year) for d in dates]
    month_idx = dates.month.values - 1

    for dept, (share, price_2016, malaria) in DEPARTMENTS.items():
        base_revenue = h["base_monthly_revenue_2016"] * share
        base_volume = base_revenue / price_2016

        season = 1 + malaria * MALARIA_SEASON[month_idx] + HARMATTAN[month_idx]
        season *= ELECTIVE_DIP[month_idx] if dept == "Surgery/Theatre" else HOLIDAY_DIP[month_idx]
        if dept == "Maternity/O&G":
            season = 1 + 0.06 * np.sin(2 * np.pi * (month_idx - 6) / 12)  # mild Sep-Oct birth peak

        noise = rng.lognormal(0, NOISE_SD, len(dates))
        volume = np.round(base_volume * growth * season * shocks * noise).astype(int)
        price = price_2016 * tariff

        for payer in ["Out-of-pocket", "NHIA/HMO", "Retainership/Other"]:
            p_share = np.array([m[payer] for m in mix_by_month])
            payer_noise = rng.normal(1, 0.03, len(dates))
            discount = NHIA_DISCOUNT if payer == "NHIA/HMO" else 1.0
            rev = volume * price * p_share * discount * payer_noise
            for i, d in enumerate(dates):
                rows.append({
                    "date": d.strftime("%Y-%m-%d"),
                    "year": d.year, "month": d.month, "quarter": (d.month - 1) // 3 + 1,
                    "hospital_id": hid, "hospital_type": h["type"],
                    "department": dept, "payer_type": payer,
                    "patient_volume": int(round(volume[i] * p_share[i])),
                    "avg_tariff_ngn": round(price[i], 2),
                    "revenue_ngn": round(max(rev[i], 0), 2),
                    "inflation_rate_pct": infl[i],
                })

df = pd.DataFrame(rows)

# --- Raw version: deliberately messy, so the cleaning step can be shown working
raw = df.copy()
miss_idx = rng.choice(raw.index, int(len(raw) * RAW_MISSING_RATE), replace=False)
raw.loc[miss_idx, "revenue_ngn"] = np.nan
out_idx = rng.choice(raw.index, RAW_OUTLIERS, replace=False)
raw.loc[out_idx, "revenue_ngn"] *= rng.choice([10, 0.05], RAW_OUTLIERS)   # data-entry errors
raw = pd.concat([raw, raw.sample(RAW_DUPLICATE_ROWS, random_state=SEED)]).sort_values(
    ["hospital_id", "date", "department", "payer_type"]).reset_index(drop=True)

# --- Convenience aggregates (what the dashboard and models mostly use)
dept_monthly = (df.groupby(["date", "year", "month", "quarter", "hospital_id", "hospital_type",
                            "department"], as_index=False)
                  .agg(revenue_ngn=("revenue_ngn", "sum"), patient_volume=("patient_volume", "sum"),
                       inflation_rate_pct=("inflation_rate_pct", "first")))
total_monthly = (df.groupby(["date", "year", "month", "quarter", "hospital_id", "hospital_type"],
                            as_index=False)
                   .agg(revenue_ngn=("revenue_ngn", "sum"), patient_volume=("patient_volume", "sum"),
                        inflation_rate_pct=("inflation_rate_pct", "first")))

os.makedirs(OUT_DIR, exist_ok=True)
df.to_csv(os.path.join(OUT_DIR, "hospital_revenue_clean.csv"), index=False)
raw.to_csv(os.path.join(OUT_DIR, "hospital_revenue_raw.csv"), index=False)
dept_monthly.to_csv(os.path.join(OUT_DIR, "department_monthly.csv"), index=False)
total_monthly.to_csv(os.path.join(OUT_DIR, "hospital_monthly_total.csv"), index=False)

print(f"Rows (clean): {len(df):,} | Rows (raw): {len(raw):,}")
print(total_monthly.groupby(["hospital_id", "year"])["revenue_ngn"].sum()
      .unstack(0).div(1e6).round(1).to_string())
