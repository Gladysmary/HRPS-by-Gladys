"""Phase 1 tests: the demo upload files exist and have the intended content.

The files are regenerated into a temporary folder, so the tests do not depend on
whatever is currently in data/uploads/.
"""

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

HRPS = Path(__file__).resolve().parents[1]
STARTER = HRPS.parent / "starter_data"


@pytest.fixture(scope="module")
def uploads(tmp_path_factory):
    out = tmp_path_factory.mktemp("uploads")
    subprocess.run([sys.executable, str(HRPS / "scripts" / "make_demo_uploads.py"), "--out", str(out)],
                   check=True, capture_output=True)
    return out


def read(uploads, name):
    return pd.read_csv(uploads / name)


def months(df):
    return pd.to_datetime(df["date"]).dt.to_period("M")


@pytest.mark.parametrize("hosp", ["TH01", "FMC01", "PVT01"])
def test_hospital_uploads_match_clean_data(uploads, hosp):
    df = read(uploads, f"{hosp}_upload.csv")
    assert list(df.columns) == ["date", "department", "revenue", "payer_type"]
    assert months(df).nunique() == 120
    assert df["revenue"].notna().all()
    clean = pd.read_csv(STARTER / "hospital_revenue_clean.csv")
    expected = clean.loc[clean["hospital_id"] == hosp, "revenue_ngn"].sum()
    assert df["revenue"].sum() == pytest.approx(expected, rel=1e-9)


def test_raw_upload_keeps_planted_problems(uploads):
    df = read(uploads, "TH01_raw_upload.csv")
    assert list(df.columns) == ["date", "department", "revenue", "payer_type"]
    assert df["revenue"].isna().sum() > 0          # missing values kept
    assert df.duplicated().sum() > 0               # duplicate rows kept


def test_split_files_add_up_to_full_upload(uploads):
    full = read(uploads, "TH01_upload.csv")
    to_2024 = read(uploads, "TH01_upload_to_2024.csv")
    new = read(uploads, "TH01_new_months_2025.csv")
    assert months(to_2024).max() == pd.Period("2024-12", "M")
    assert set(months(new).astype(str)) == {f"2025-{m:02d}" for m in range(1, 13)}
    assert len(to_2024) + len(new) == len(full)
    assert to_2024["revenue"].sum() + new["revenue"].sum() == pytest.approx(full["revenue"].sum())


def test_shock_file_cuts_pharmacy_and_total_by_35_percent(uploads):
    normal = read(uploads, "TH01_new_months_2025.csv")
    shock = read(uploads, "TH01_new_months_2025_shock.csv")
    for frame in (normal, shock):
        frame["month"] = months(frame).astype(str)
    total_n = normal.groupby("month")["revenue"].sum()
    total_s = shock.groupby("month")["revenue"].sum()
    ph = lambda f: f[f["department"] == "Pharmacy"].groupby("month")["revenue"].sum()
    ratio_total, ratio_ph = total_s / total_n, ph(shock) / ph(normal)
    for m in ["2025-03", "2025-04"]:
        assert ratio_total[m] == pytest.approx(0.65, abs=1e-6)
        assert ratio_ph[m] == pytest.approx(0.65, abs=1e-6)
    other = [m for m in ratio_total.index if m not in ("2025-03", "2025-04")]
    assert (ratio_total[other] - 1).abs().max() < 1e-6   # other months unchanged


def test_demo_hospital_has_five_new_departments(uploads):
    df = read(uploads, "Demo_Hospital_5_depts.csv")
    assert list(df.columns) == ["date", "department", "revenue"]
    assert sorted(df["department"].unique()) == ["Dental", "Eye Clinic", "Laboratory", "Pharmacy", "Physiotherapy"]
    assert months(df).nunique() == 48
    assert (df["revenue"] > 0).all()


def test_maryland_upload(uploads):
    df = read(uploads, "MD_H09_upload.csv")
    assert list(df.columns) == ["date", "department", "revenue"]
    assert df["department"].nunique() == 9 and "Other Services" in set(df["department"])
    assert months(df).min() == pd.Period("2016-07", "M")
    assert months(df).max() == pd.Period("2026-06", "M")


def test_bad_files_have_their_defect(uploads):
    assert "revenue" not in read(uploads, "bad_missing_column.csv").columns
    dates = read(uploads, "bad_invalid_dates.csv")["date"]
    assert pd.to_datetime(dates, errors="coerce", format="%Y-%m-%d").isna().sum() == 3
    rev = read(uploads, "bad_non_numeric_revenue.csv")["revenue"]
    assert pd.to_numeric(rev, errors="coerce").isna().sum() == 3
    assert months(read(uploads, "bad_only_24_months.csv")).nunique() == 24
