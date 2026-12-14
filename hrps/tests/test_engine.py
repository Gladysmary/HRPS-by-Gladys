"""Phase 2 tests: validation, cleaning, forecasting engine, monitoring of new data.

The full TH01 pipeline (all five models) runs once per test session (about 2-3 minutes).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from engine import TOTAL
from engine.backtest import origin_ends
from engine.cleaning import clean, validate
from engine.features import load_macro, macro_features
from engine.models import HoltWinters, SeasonalNaive, XGBoost
from engine.pipeline import (AppendError, append_new_months, compute_alerts, load_and_clean,
                             run_pipeline, temporal_view)
from engine.reconcile import coherence_error, reconcile

HRPS = Path(__file__).resolve().parents[1]
UPLOADS = HRPS / "data" / "uploads"
STARTER = HRPS.parent / "starter_data"
FAST_MODELS = [SeasonalNaive, HoltWinters, XGBoost]   # used where the model choice does not matter
quiet = lambda *a: None


def csv(name):
    return pd.read_csv(UPLOADS / name)


# ---------------------------------------------------------------- validation (FR4)

@pytest.mark.parametrize("name, phrase", [
    ("bad_missing_column.csv", "Missing required column"),
    ("bad_invalid_dates.csv", "could not be read"),
    ("bad_non_numeric_revenue.csv", "not numbers"),
    ("bad_only_24_months.csv", "at least 36"),
])
def test_bad_files_are_rejected_with_clear_message(name, phrase):
    v = validate(csv(name))
    assert not v.ok
    assert any(phrase in e for e in v.errors), v.errors


@pytest.mark.parametrize("name", ["TH01_upload.csv", "MD_H09_upload.csv", "Demo_Hospital_5_depts.csv",
                                  "TH01_raw_upload.csv"])
def test_good_files_pass_validation(name):
    assert validate(csv(name)).ok


def test_column_aliases_are_accepted():
    df = csv("Demo_Hospital_5_depts.csv").rename(columns={"date": "Month", "department": "dept",
                                                          "revenue": "revenue_ngn"})
    v = validate(df)
    assert v.ok and list(v.data.columns) == ["month", "department", "revenue"]


def test_too_many_columns_rejected():
    df = csv("Demo_Hospital_5_depts.csv")
    for i in range(40):
        df[f"extra{i}"] = 1
    v = validate(df)
    assert not v.ok and "columns" in v.errors[0]


def test_reserved_total_name_rejected():
    df = csv("Demo_Hospital_5_depts.csv")
    df.loc[df["department"] == "Dental", "department"] = "Hospital Total"
    assert not validate(df).ok


# ---------------------------------------------------------------- cleaning (FR5)

def planted_outliers():
    """The data-entry errors planted in the raw file, found by comparing it with the clean file."""
    key = ["date", "hospital_id", "department", "payer_type"]
    raw = pd.read_csv(STARTER / "hospital_revenue_raw.csv").drop_duplicates()
    cl = pd.read_csv(STARTER / "hospital_revenue_clean.csv")
    m = raw.merge(cl[key + ["revenue_ngn"]], on=key, suffixes=("", "_true"))
    m = m[m["revenue_ngn"].notna() & ((m["revenue_ngn"] / m["revenue_ngn_true"] - 1).abs() > 0.01)]
    return {(r.hospital_id, r.date[:7], r.department, r.payer_type) for r in m.itertuples()}


def found_outliers(report, hosp):
    return {(hosp, c["month"], c["department"], c["payer_type"])
            for c in report["changes"] if c["action"].startswith("outlier")}


def test_cleaning_acceptance_TH01_raw():
    """All planted errors in TH01 are found, with no false positives."""
    v = validate(csv("TH01_raw_upload.csv"))
    long, rep = clean(v.data, v.has_payer)
    expected = {p for p in planted_outliers() if p[0] == "TH01"}
    assert len(expected) == 4
    assert found_outliers(rep, "TH01") == expected
    assert rep["duplicates_removed"] == 4
    assert rep["values_filled"] == int(csv("TH01_raw_upload.csv").drop_duplicates()["revenue"].isna().sum())
    assert long["revenue"].notna().all() and (long["revenue"] > 0).all()


def test_cleaning_finds_all_six_planted_outliers_in_full_raw_file():
    raw = pd.read_csv(STARTER / "hospital_revenue_raw.csv").rename(columns={"revenue_ngn": "revenue"})
    found = set()
    for hosp, sub in raw.groupby("hospital_id"):
        v = validate(sub[["date", "department", "revenue", "payer_type"]])
        found |= found_outliers(clean(v.data, True)[1], hosp)
    assert len(planted_outliers()) == 6
    assert found == planted_outliers()


def test_genuine_shocks_survive_cleaning():
    v = validate(csv("TH01_raw_upload.csv"))
    long, rep = clean(v.data, v.has_payer)
    shock_months = ["2020-04", "2020-05", "2021-08", "2021-09", "2021-10",
                    "2023-06", "2023-07", "2023-08", "2023-09"]
    changed = {c["month"] for c in rep["changes"] if c["action"].startswith("outlier")}
    assert not changed & set(shock_months)
    truth = csv("TH01_upload.csv").assign(month=lambda d: pd.to_datetime(d["date"]).dt.strftime("%Y-%m"))
    truth = truth.groupby("month")["revenue"].sum()
    got = long.assign(m=long["month"].dt.strftime("%Y-%m")).groupby("m")["revenue"].sum()
    for m in shock_months:     # the dip is still there: cleaned total within 3% of the true total
        assert got[m] == pytest.approx(truth[m], rel=0.03)
    assert got["2020-04"] < 0.75 * got["2020-02"]     # COVID dip kept


def test_zero_and_negative_values_are_errors():
    df = csv("Demo_Hospital_5_depts.csv")
    df.loc[10, "revenue"] = 0
    df.loc[60, "revenue"] = -5000
    v = validate(df)
    long, rep = clean(v.data)
    assert rep["nonpositive_replaced"] == 2
    assert (long["revenue"] > 0).all()


def test_missing_month_is_inserted_and_filled():
    df = csv("Demo_Hospital_5_depts.csv")
    df = df[df["date"] != "2023-05-01"]
    long, rep = clean(validate(df).data)
    assert rep["months_inserted"] == 1 and rep["values_filled"] == 5
    assert long["month"].nunique() == 48


# ---------------------------------------------------------------- forecasting (FR7, FR8)

@pytest.fixture(scope="module")
def th01():
    long, _ = load_and_clean(UPLOADS / "TH01_upload.csv")
    return run_pipeline(long, "NGN", log=quiet)


def test_forecast_shape_and_positivity(th01):
    fc = th01["forecasts"]
    assert len(fc) == 12 * len(th01["series"])
    assert set(fc["series"]) == set(th01["series"]) and TOTAL in th01["series"]
    assert fc["month"].min() == pd.Timestamp("2026-01-01") and fc["month"].max() == pd.Timestamp("2026-12-01")
    assert fc[["forecast", "lower", "upper"]].notna().all().all()
    assert (fc[["forecast", "lower", "upper"]] > 0).all().all()


def test_reconciled_forecasts_are_coherent(th01):
    wide = th01["forecasts"].pivot(index="month", columns="series", values="forecast")
    depts = [s for s in th01["series"] if s != TOTAL]
    gap = ((wide[depts].sum(axis=1) - wide[TOTAL]).abs() / wide[TOTAL]).max()
    assert gap < 1e-4                                   # within 0.01%


def test_ranges_contain_point_forecast(th01):
    fc = th01["forecasts"]
    assert (fc["lower"] < fc["forecast"]).all() and (fc["forecast"] < fc["upper"]).all()
    # ranges widen (or stay equal) when the sigma of the band grows; sigma values are sensible
    for s, sig in th01["sigmas"].items():
        assert all(0 < x < 1 for x in sig), (s, sig)


def test_backtest_selection_and_baseline_comparison(th01):
    sel = th01["selection"]
    assert th01["n_origins"] == 3
    assert set(sel["series"]) == set(th01["series"])
    m = th01["metrics"]
    assert set(m["model"]) == {"Seasonal naive", "Holt-Winters", "SARIMA", "Random Forest", "XGBoost"}
    for r in sel.itertuples():                          # chosen model has the lowest MASE
        assert r.MASE == pytest.approx(m.loc[m["series"] == r.series, "MASE"].min())
        assert r.beats_baseline == (r.MASE < r.baseline_MASE)
    assert set(th01["reconciliation"]["method"]) == {"base", "bottom_up", "ols", "wls_struct"}


def test_training_time_under_5_minutes(th01):
    print(f"\nTH01 full training time: {th01['timings']['total_s']:.1f} s")
    assert th01["timings"]["total_s"] < 300


def test_reconciliation_methods_on_small_example():
    base = pd.DataFrame([[100.0, 30.0, 50.0]], columns=["T", "a", "b"])
    for meth in ["bottom_up", "ols", "wls_struct"]:
        assert coherence_error(reconcile(base, meth)) < 1e-12
    assert reconcile(base, "bottom_up").iloc[0, 0] == pytest.approx(80.0)
    # WLS structural: W = diag(2,1,1). By hand: minimise (T-100)^2/2 + (a-30)^2 + (b-50)^2
    # with T = a + b. By symmetry a = 30 + x, b = 50 + x; setting the derivative to zero gives x = 5,
    # so a = 35, b = 55, T = 90.
    wls = reconcile(base, "wls_struct").iloc[0]
    assert list(wls) == pytest.approx([90.0, 35.0, 55.0])
    # OLS (W = I): x = 20/3, so T = 80 + 40/3
    assert reconcile(base, "ols").iloc[0, 0] == pytest.approx(80 + 40 / 3)


def test_backtest_origins():
    assert origin_ends(120) == [83, 95, 107]   # last test month = last data month (index 119)
    assert origin_ends(48) == [23, 35]         # short data: fewer origins, >= 24 training months
    assert origin_ends(36) == [23]


# ---------------------------------------------------------------- temporal views

def test_temporal_sums_and_projection():
    idx = pd.date_range("2024-01-01", "2026-02-01", freq="MS")
    Y = pd.DataFrame({TOTAL: np.arange(1, len(idx) + 1) * 10.0}, index=idx)
    months = pd.date_range("2026-03-01", periods=12, freq="MS")
    fc = pd.DataFrame({"month": months, "series": TOTAL, "forecast": 100.0, "lower": 90.0, "upper": 110.0})
    q = temporal_view(Y, fc, "Q").set_index("period")
    # Q1 2026 = Jan + Feb actual (250 + 260) + March forecast (100): a projection
    assert q.loc["2026-Q1", "forecast"] == pytest.approx(250 + 260 + 100)
    assert q.loc["2026-Q1", "status"] == "projection"
    assert q.loc["2026-Q2", "forecast"] == pytest.approx(300) and q.loc["2026-Q2", "status"] == "forecast"
    assert q.loc["2027-Q1", "status"] == "incomplete"           # only Jan-Feb 2027 forecast
    a = temporal_view(Y, fc, "A").set_index("period")
    assert a.loc["2026", "forecast"] == pytest.approx(250 + 260 + 10 * 100)
    assert a.loc["2026", "status"] == "projection"


def test_temporal_views_of_real_run_add_up(th01):
    m = temporal_view(th01["Y"], th01["forecasts"], "M")
    q = temporal_view(th01["Y"], th01["forecasts"], "Q")
    a = temporal_view(th01["Y"], th01["forecasts"], "A")
    for s in th01["series"]:
        total = m.loc[m["series"] == s, "forecast"].sum()
        assert q.loc[q["series"] == s, "forecast"].sum() == pytest.approx(total)
        assert a.loc[a["series"] == s, "forecast"].sum() == pytest.approx(total)


# ---------------------------------------------------------------- any hospital / currency

def test_five_department_made_up_hospital_trains():
    long, _ = load_and_clean(UPLOADS / "Demo_Hospital_5_depts.csv")
    res = run_pipeline(long, "NGN", log=quiet)
    assert sorted(res["series"]) == sorted([TOTAL, "Dental", "Physiotherapy", "Eye Clinic", "Laboratory", "Pharmacy"])
    assert len(res["forecasts"]) == 12 * 6 and (res["forecasts"]["forecast"] > 0).all()
    assert res["n_origins"] == 2 and res["coherence_error"] < 1e-4


def test_macro_features_dropped_for_usd_and_carried_forward_past_end():
    macro = load_macro()
    ex, warn = macro_features(pd.date_range("2016-07-01", "2026-06-01", freq="MS"), "USD", macro)
    assert ex is None and "not used" in warn[0]
    ex, warn = macro_features(pd.date_range("2016-01-01", "2026-06-01", freq="MS"), "NGN", macro)
    assert any("carried forward for 6 month(s)" in w for w in warn)
    assert ex.loc["2026-06-01", "infl"] == macro["inflation"].iloc[-1]
    assert ex.notna().all().all()


# ---------------------------------------------------------------- monitoring (FR15, FR16)

@pytest.fixture(scope="module")
def to_2024():
    long, _ = load_and_clean(UPLOADS / "TH01_upload_to_2024.csv")
    return long, run_pipeline(long, "NGN", models=FAST_MODELS, log=quiet)


def test_append_new_months(to_2024):
    history, _ = to_2024
    combined, new_rows, rep = append_new_months(history, csv("TH01_new_months_2025.csv"))
    assert combined["month"].nunique() == 120 and new_rows["month"].nunique() == 12
    full, _ = load_and_clean(UPLOADS / "TH01_upload.csv")
    assert combined["revenue"].sum() == pytest.approx(full["revenue"].sum())
    assert rep["outliers_replaced"] == 0


def test_append_rejects_existing_months_unless_confirmed(to_2024):
    history, _ = to_2024
    with pytest.raises(AppendError) as e:
        append_new_months(history, csv("TH01_upload_to_2024.csv").query("date >= '2024-07-01'"))
    assert "already exist" in str(e.value) and len(e.value.existing_months) == 6
    combined, _, rep = append_new_months(history, csv("TH01_upload_to_2024.csv").query("date >= '2024-07-01'"),
                                         replace=True)
    assert combined["month"].nunique() == 108 and len(rep["replaced_months"]) == 6


def test_append_rejects_unknown_department(to_2024):
    history, _ = to_2024
    bad = csv("TH01_new_months_2025.csv").replace({"Pharmacy": "Canteen"})
    with pytest.raises(AppendError, match="not in this dataset"):
        append_new_months(history, bad)


def test_append_detects_outlier_in_new_rows(to_2024):
    history, _ = to_2024
    new = csv("TH01_new_months_2025.csv")
    rows = (new["date"] == "2025-06-01") & (new["department"] == "Laboratory")
    new.loc[rows, "revenue"] *= 10
    _, new_rows, rep = append_new_months(history, new)
    assert rep["outliers_replaced"] == 1
    assert rep["changes"][0]["month"] == "2025-06" and rep["changes"][0]["department"] == "Laboratory"


def test_shock_file_raises_alerts_for_pharmacy_and_total(to_2024):
    history, res = to_2024
    _, new_rows, _ = append_new_months(history, csv("TH01_new_months_2025_shock.csv"))
    alerts, n = compute_alerts(new_rows, res["forecasts"])
    hits = {(a["series"], a["month"].strftime("%Y-%m")) for a in alerts}
    for s in ["Pharmacy", TOTAL]:
        for m in ["2025-03", "2025-04"]:
            assert (s, m) in hits
    a = next(a for a in alerts if a["series"] == TOTAL and a["month"] == pd.Timestamp("2025-03-01"))
    assert a["direction"] == "below" and a["pct_diff"] < -20


def test_normal_file_alerts_are_the_january_2025_price_step(to_2024):
    """Agreed finding (see CHAPTER4_NOTES, Limitations L1): the 'normal' 2025 file has a
    January price step of +35.6%, about twice any earlier January step, after 2024's 33%
    inflation. Models trained to Dec 2024 cannot foresee it, so many 2025 months fall above
    the range. The test checks that every alert is an upward miss, starting in January 2025;
    the coverage is measured and reported, not asserted."""
    history, res = to_2024
    _, new_rows, _ = append_new_months(history, csv("TH01_new_months_2025.csv"))
    alerts, n = compute_alerts(new_rows, res["forecasts"])
    print(f"\nNormal 2025 months: {len(alerts)} alerts out of {n} comparisons "
          f"(coverage {100 * (1 - len(alerts) / n):.1f}%)")
    assert n == 12 * 9
    assert alerts and all(a["direction"] == "above" for a in alerts)
    assert min(a["month"] for a in alerts) == pd.Timestamp("2025-01-01")
    assert any(a["series"] == TOTAL and a["month"] == pd.Timestamp("2025-01-01") for a in alerts)
