"""Create the demo upload files used to test and demonstrate the system.

Every file is written in the upload template format of Table 3.7 of the report:

    date, department, revenue[, payer_type]

Run from the hrps/ folder:

    python scripts/make_demo_uploads.py

By default the starter data is read from ../starter_data (the folder next to hrps/).
A different folder can be given with --starter. Output goes to data/uploads/.

This script never reads data/private/.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HRPS_DIR = Path(__file__).resolve().parents[1]
DEFAULT_STARTER = HRPS_DIR.parent / "starter_data"
DEFAULT_OUT = HRPS_DIR / "data" / "uploads"

TEMPLATE_COLS = ["date", "department", "revenue", "payer_type"]

# Artificial shock used in TH01_new_months_2025_shock.csv.
# Every department is cut, so Pharmacy and the hospital total both fall by exactly 35%.
SHOCK_MONTHS = ["2025-03-01", "2025-04-01"]
SHOCK_FACTOR = 0.65

SEED = 2024  # fixed seed for the made-up 5-department hospital


def to_template(df, with_payer=True):
    """Keep only the template columns, renamed from the starter-data names."""
    out = df.rename(columns={"revenue_ngn": "revenue"})
    cols = TEMPLATE_COLS if with_payer else TEMPLATE_COLS[:3]
    out = out[cols].sort_values(cols[:2] + (["payer_type"] if with_payer else []))
    return out.reset_index(drop=True)


def write(df, out_dir, name):
    path = out_dir / name
    # Missing revenue values stay as empty cells (needed for the raw file).
    df.to_csv(path, index=False, float_format="%.2f")
    months = pd.to_datetime(df["date"], errors="coerce").dt.to_period("M").nunique() if "date" in df else 0
    print(f"  {name:38s} {len(df):6d} rows  {months:4d} months")
    return path


def make_demo_hospital(rng):
    """A made-up hospital with 5 departments that are not in the starter data.

    48 months (Jan 2022 - Dec 2025), in Naira. Revenue = level x yearly price step
    x seasonality x random noise. It exists only to show that the system is not
    tied to the starter data's department names or count.
    """
    depts = {  # department: base monthly revenue in Jan 2022 (Naira)
        "Dental": 4_200_000,
        "Physiotherapy": 2_600_000,
        "Eye Clinic": 3_400_000,
        "Laboratory": 9_800_000,
        "Pharmacy": 15_500_000,
    }
    dates = pd.date_range("2022-01-01", periods=48, freq="MS")
    years = dates.year - 2022
    price = 1.20 ** years                         # prices step up 20% each January
    growth = 1.004 ** np.arange(48)               # slow volume growth
    season = 1 + 0.08 * np.sin(2 * np.pi * (dates.month - 4) / 12)   # mid-year peak
    rows = []
    for dept, base in depts.items():
        noise = rng.normal(1.0, 0.06, size=48)
        rev = base * price * growth * season * noise
        rows += [{"date": d.strftime("%Y-%m-%d"), "department": dept, "revenue": round(v, 2)}
                 for d, v in zip(dates, rev)]
    return pd.DataFrame(rows)


def make_bad_files(th01_dept, out_dir):
    """Files that must be rejected by validation (FR4). Built from TH01 department totals."""
    base = th01_dept[["date", "department", "revenue"]].copy()

    # 1. Required column 'revenue' is missing.
    write(base[["date", "department"]], out_dir, "bad_missing_column.csv")

    # 2. Some dates cannot be read as dates.
    bad = base.copy().astype({"date": str})
    bad.loc[[5, 40, 300], "date"] = ["2016-13-01", "not a date", "31/31/2019"]
    write(bad, out_dir, "bad_invalid_dates.csv")

    # 3. Some revenue values are text, not numbers.
    bad = base.copy().astype({"revenue": object})
    bad.loc[[7, 99, 512], "revenue"] = ["abc", "twelve million", "12,5O0"]
    write(bad, out_dir, "bad_non_numeric_revenue.csv")

    # 4. Valid format but only 24 months (Jan 2024 - Dec 2025); 36 are required.
    short = base[base["date"] >= "2024-01-01"].reset_index(drop=True)
    write(short, out_dir, "bad_only_24_months.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--starter", type=Path, default=DEFAULT_STARTER, help="folder with the starter CSV files")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output folder (default data/uploads)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"Reading starter data from {args.starter}")
    print(f"Writing upload files to   {args.out}")

    clean = pd.read_csv(args.starter / "hospital_revenue_clean.csv")
    raw = pd.read_csv(args.starter / "hospital_revenue_raw.csv")
    maryland = pd.read_csv(args.starter / "maryland_H09_upload.csv")

    # --- One upload per synthetic hospital (department x payer level) ---
    for hosp in ["TH01", "FMC01", "PVT01"]:
        write(to_template(clean[clean["hospital_id"] == hosp]), args.out, f"{hosp}_upload.csv")

    # --- Raw TH01 copy with the planted problems, unchanged (tests the cleaning module) ---
    # Duplicates are kept as they are, so the file is not sorted/deduplicated here.
    th01_raw = raw[raw["hospital_id"] == "TH01"].rename(columns={"revenue_ngn": "revenue"})
    write(th01_raw[TEMPLATE_COLS].reset_index(drop=True), args.out, "TH01_raw_upload.csv")

    # --- Split TH01 for the add-new-months demo (FR15/FR16) ---
    th01 = to_template(clean[clean["hospital_id"] == "TH01"])
    write(th01[th01["date"] < "2025-01-01"].reset_index(drop=True), args.out, "TH01_upload_to_2024.csv")
    new_2025 = th01[th01["date"] >= "2025-01-01"].reset_index(drop=True)
    write(new_2025, args.out, "TH01_new_months_2025.csv")

    # ARTIFICIAL TEST SCENARIO: every department cut by 35% in Mar-Apr 2025,
    # so Pharmacy and the hospital total both fall by 35% and alerts must fire.
    shock = new_2025.copy()
    in_shock = shock["date"].isin(SHOCK_MONTHS)
    shock.loc[in_shock, "revenue"] = shock.loc[in_shock, "revenue"] * SHOCK_FACTOR
    write(shock, args.out, "TH01_new_months_2025_shock.csv")

    # --- Made-up hospital with 5 differently named departments ---
    write(make_demo_hospital(np.random.default_rng(SEED)), args.out, "Demo_Hospital_5_depts.csv")

    # --- Real data: Maryland hospital MD-H09 (US dollars, no payer type) ---
    write(maryland[["date", "department", "revenue"]], args.out, "MD_H09_upload.csv")

    # --- Bad files for validation tests ---
    th01_dept = th01.groupby(["date", "department"], as_index=False)["revenue"].sum()
    make_bad_files(th01_dept, args.out)
    print("Done. See data/uploads/README.md for what each file is for.")


if __name__ == "__main__":
    main()
