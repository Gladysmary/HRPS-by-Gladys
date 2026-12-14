"""Evaluation for Chapter 4. Runs the full pipeline (all five models) and saves tables and
figures to reports/.

    python scripts/run_evaluation.py

1. TH01 (main dataset), TH01_raw (cleaning demonstration) and MD_H09 (real Maryland data):
   cleaning, backtest metrics, selected models, reconciliation comparison, forecasts, runtimes.
2. Add-new-months demonstration: train on TH01 to Dec 2024, then add the normal 2025 months
   and, separately, the artificial shock months; count alerts and the share of 2025 actuals
   inside the 80% range (coverage).
3. Figures, and reports/worked_examples.json with real numbers for HOW_IT_WORKS.md.
Takes roughly 10-15 minutes.
"""

import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from engine import TOTAL  # noqa: E402
from engine.cleaning import clean, to_wide_with_total, validate  # noqa: E402
from engine.features import build_rows, load_macro, macro_features  # noqa: E402
from engine.models import HoltWinters, Sarima  # noqa: E402
from engine.pipeline import append_new_months, compute_alerts, run_pipeline  # noqa: E402

HRPS = Path(__file__).resolve().parents[1]
UPLOADS = HRPS / "data" / "uploads"
REPORTS = HRPS / "reports"
FIGS = REPORTS / "figures"
DATASETS = [("TH01", "TH01_upload.csv", "NGN"), ("TH01_raw", "TH01_raw_upload.csv", "NGN"),
            ("MD_H09", "MD_H09_upload.csv", "USD")]
FIG_DEPTS = ["Pharmacy", "Laboratory", "Surgery/Theatre"]
MODEL_ORDER = ["Seasonal naive", "Holt-Winters", "SARIMA", "Random Forest", "XGBoost"]


def log(*a):
    print(*a, flush=True)


def load(name):
    t0 = time.perf_counter()
    v = validate(pd.read_csv(UPLOADS / name))
    assert v.ok, v.errors
    long, report = clean(v.data, v.has_payer)
    return long, report, time.perf_counter() - t0


def save_run(key, res, report, clean_s):
    res["metrics"].to_csv(REPORTS / f"metrics_{key}.csv", index=False, float_format="%.4f")
    res["selection"].to_csv(REPORTS / f"selected_models_{key}.csv", index=False, float_format="%.4f")
    res["reconciliation"].to_csv(REPORTS / f"reconciliation_{key}.csv", index=False, float_format="%.4f")
    res["forecasts"].to_csv(REPORTS / f"forecasts_{key}.csv", index=False, float_format="%.2f")
    t = res["timings"]
    row = {"dataset": key, "months": len(res["Y"]), "series": len(res["series"]), "origins": res["n_origins"],
           "cleaning_s": round(clean_s, 2), "total_training_s": round(t["total_s"], 1),
           "backtest_s": round(t["backtest_s"], 1), "final_fit_s": round(t["final_s"], 1)}
    row.update({f"backtest_{k}_s": round(v, 1) for k, v in t["per_model_backtest_s"].items()})
    clean_row = {"dataset": key, **{k: report[k] for k in ["rows_in", "level", "duplicates_removed",
                                                           "months_inserted", "values_filled", "outliers_replaced",
                                                           "nonpositive_replaced", "months", "first_month",
                                                           "last_month"]},
                 "departments": len(report["departments"])}
    return row, clean_row


def recon_summary(key, res):
    r = res["reconciliation"]
    out = r.groupby("method")[["MAE", "MASE", "MAPE"]].mean().reset_index()
    out.insert(0, "dataset", key)
    tot = r[r["series"] == TOTAL].set_index("method")["MASE"]
    out["MASE_total"] = out["method"].map(tot)
    return out


def fig_forecast(key, res, series_list, currency):
    Y, fc = res["Y"], res["forecasts"]
    fig, axes = plt.subplots(len(series_list), 1, figsize=(9, 2.8 * len(series_list)), sharex=True)
    scale = 1e6
    unit = "₦ million" if currency == "NGN" else "US$ million"
    for ax, s in zip(np.atleast_1d(axes), series_list):
        h = Y[s].iloc[-36:]
        f = fc[fc["series"] == s].sort_values("month")
        ax.plot(h.index, h / scale, color="black", lw=1.6, label="Actual")
        ax.plot(f["month"], f["forecast"] / scale, color="#2563eb", lw=1.6, ls="--", label="Forecast (reconciled)")
        ax.fill_between(f["month"], f["lower"] / scale, f["upper"] / scale, color="#2563eb", alpha=0.18, label="80% range")
        ax.set_title(f"{s} – model: {res['selected'][s]}", fontsize=10)
        ax.set_ylabel(unit)
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    path = FIGS / f"forecast_{key}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def fig_mase(key, res):
    m = res["metrics"].pivot(index="series", columns="model", values="MASE")[MODEL_ORDER]
    order = [TOTAL] + [s for s in m.index if s != TOTAL]
    m = m.loc[order]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    x = np.arange(len(m))
    w = 0.16
    colors = ["#9ca3af", "#f59e0b", "#10b981", "#8b5cf6", "#2563eb"]
    for i, (model, c) in enumerate(zip(MODEL_ORDER, colors)):
        ax.bar(x + (i - 2) * w, m[model], w, label=model, color=c)
    ax.axhline(1, color="black", lw=0.8, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels(m.index, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("MASE (lower is better)")
    ax.set_title(f"Backtest MASE by model and series – {key}")
    ax.legend(fontsize=8, ncol=5)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = FIGS / f"mase_by_model_{key}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def fig_monitoring(res24, new_wide, alerts, name, title):
    fc = res24["forecasts"]
    series = [TOTAL] + FIG_DEPTS
    fig, axes = plt.subplots(len(series), 1, figsize=(9, 2.6 * len(series)), sharex=True)
    hits = {(a["series"], a["month"]) for a in alerts}
    for ax, s in zip(axes, series):
        h = res24["Y"][s].iloc[-24:] / 1e6
        f = fc[fc["series"] == s].sort_values("month")
        act = new_wide[s] / 1e6
        ax.plot(h.index, h, color="black", lw=1.4, label="Actual (training data)")
        ax.plot(f["month"], f["forecast"] / 1e6, color="#2563eb", ls="--", lw=1.5, label="Forecast made in Dec 2024")
        ax.fill_between(f["month"], f["lower"] / 1e6, f["upper"] / 1e6, color="#2563eb", alpha=0.18, label="80% range")
        ax.plot(act.index, act, color="#111827", lw=1.4, marker="o", ms=3, label="Actual 2025 (new months)")
        red = [m for m in act.index if (s, m) in hits]
        ax.scatter(red, act[red], color="#dc2626", zorder=5, s=30, label="Alert")
        ax.set_title(s, fontsize=10)
        ax.set_ylabel("₦ million")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7, loc="upper left", ncol=2)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    path = FIGS / name
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def fig_cleaning(raw_name, long_clean, report):
    """Department totals of TH01 raw (before cleaning) vs after cleaning, for the departments with errors."""
    raw = pd.read_csv(UPLOADS / raw_name)
    raw["month"] = pd.to_datetime(raw["date"]).dt.to_period("M").dt.to_timestamp()
    raw = raw.drop_duplicates()
    before = raw.groupby(["month", "department"])["revenue"].sum(min_count=1).unstack()
    after = long_clean.pivot(index="month", columns="department", values="revenue")
    depts = sorted({c["department"] for c in report["changes"] if c["action"].startswith("outlier")})
    fig, axes = plt.subplots(len(depts), 1, figsize=(9, 2.4 * len(depts)), sharex=True)
    for ax, d in zip(np.atleast_1d(axes), depts):
        ax.plot(before.index, before[d] / 1e6, color="#dc2626", lw=1, label="Before cleaning (department total)")
        ax.plot(after.index, after[d] / 1e6, color="black", lw=1.2, label="After cleaning")
        ax.set_title(d, fontsize=10)
        ax.set_ylabel("₦ million")
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].legend(fontsize=8)
    fig.suptitle("TH01_raw: effect of cleaning (outliers replaced; COVID, strike and 2023 dips kept)", fontsize=10)
    fig.tight_layout()
    path = FIGS / "cleaning_TH01_raw.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def monitoring(scenario, history, res24, filename):
    combined, new_rows, rep = append_new_months(history, pd.read_csv(UPLOADS / filename))
    alerts, n = compute_alerts(new_rows, res24["forecasts"])
    a = pd.DataFrame(alerts)
    wide = new_rows.pivot(index="month", columns="department", values="revenue")
    wide.insert(0, TOTAL, wide.sum(axis=1))
    per_series = []
    for s in res24["series"]:
        k = sum(1 for x in alerts if x["series"] == s)
        per_series.append({"scenario": scenario, "series": s, "months": 12, "alerts": k,
                           "coverage_pct": round(100 * (12 - k) / 12, 1)})
    summary = {"scenario": scenario, "file": filename, "comparisons": n, "alerts": len(alerts),
               "above": int((a["direction"] == "above").sum()) if len(a) else 0,
               "below": int((a["direction"] == "below").sum()) if len(a) else 0,
               "coverage_pct": round(100 * (1 - len(alerts) / n), 1),
               "outliers_in_new_rows": rep["outliers_replaced"]}
    if len(a):
        a["month"] = a["month"].dt.strftime("%Y-%m")
        a.to_csv(REPORTS / f"alerts_{scenario}.csv", index=False, float_format="%.2f")
    return summary, per_series, wide, alerts


def main():
    REPORTS.mkdir(exist_ok=True)
    FIGS.mkdir(exist_ok=True)
    macro = load_macro()
    runtimes, cleaning_rows, recon_rows, examples = [], [], [], {}
    results = {}
    t_all = time.perf_counter()
    for key, fname, cur in DATASETS:
        log(f"== {key} ({fname}, {cur})")
        long, report, clean_s = load(fname)
        res = run_pipeline(long, cur, macro=macro, log=log)
        results[key] = (res, long, report)
        rt, cr = save_run(key, res, report, clean_s)
        runtimes.append(rt)
        cleaning_rows.append(cr)
        recon_rows.append(recon_summary(key, res))
        fig_mase(key, res)
        fig_forecast(key, res, [TOTAL] + FIG_DEPTS, cur)
        if key == "TH01_raw":
            Path(REPORTS / "cleaning_report_TH01_raw.json").write_text(json.dumps(report, indent=2, default=str))
            pd.DataFrame(report["changes"]).to_csv(REPORTS / "cleaning_changes_TH01_raw.csv", index=False)
            fig_cleaning(fname, long, report)

    # ---- add-new-months demonstration (FR15/FR16)
    log("== Add-new-months demo: TH01 trained to Dec 2024")
    hist, rep24, clean_s = load("TH01_upload_to_2024.csv")
    res24 = run_pipeline(hist, "NGN", macro=macro, log=log)
    res24["selection"].to_csv(REPORTS / "selected_models_TH01_to_2024.csv", index=False, float_format="%.4f")
    runtimes.append(save_run("TH01_to_2024", res24, rep24, clean_s)[0])
    mon, per_series = [], []
    for scenario, fname, title in [
            ("normal_2025", "TH01_new_months_2025.csv", "Normal 2025 months vs forecasts made in Dec 2024"),
            ("shock_2025", "TH01_new_months_2025_shock.csv",
             "ARTIFICIAL SHOCK (all departments -35% in Mar-Apr 2025) vs forecasts made in Dec 2024")]:
        summary, ps, wide, alerts = monitoring(scenario, hist, res24, fname)
        mon.append(summary)
        per_series += ps
        fig_monitoring(res24, wide, alerts, f"monitoring_{scenario}.png", title)
        log(f"  {scenario}: {summary}")
    pd.DataFrame(mon).to_csv(REPORTS / "monitoring_summary.csv", index=False)
    pd.DataFrame(per_series).to_csv(REPORTS / "monitoring_coverage_by_series.csv", index=False)

    # ---- tables across datasets
    pd.DataFrame(runtimes).to_csv(REPORTS / "runtimes.csv", index=False)
    pd.DataFrame(cleaning_rows).to_csv(REPORTS / "cleaning_summary.csv", index=False)
    pd.concat(recon_rows).to_csv(REPORTS / "reconciliation_summary.csv", index=False, float_format="%.4f")

    # ---- worked examples with real numbers (TH01)
    res, long, _ = results["TH01"]
    Y = res["Y"]
    fc = res["forecasts"]
    jan = pd.Timestamp("2026-01-01")
    f_jan = fc[fc["month"] == jan].set_index("series")
    examples["cleaning_example"] = next(c for c in results["TH01_raw"][2]["changes"]
                                        if c["action"].startswith("outlier"))
    examples["cleaning_counts_TH01_raw"] = {k: results["TH01_raw"][2][k] for k in
                                            ["rows_in", "duplicates_removed", "values_filled", "outliers_replaced"]}
    examples["seasonal_naive_total_jan2026"] = {"jan2025_actual": float(Y.at[pd.Timestamp("2025-01-01"), TOTAL])}
    exog, _ = macro_features(Y.index, "NGN", macro)
    X, _, info = build_rows(Y, exog, origin="last")
    row = X[(info["_series"] == "Pharmacy").values & (info["h"] == 1).values].iloc[0]
    examples["feature_row_pharmacy_origin_dec2025_h1"] = {k: float(v) for k, v in row.items()}
    examples["pharmacy_dec2025_actual"] = float(Y.at[pd.Timestamp("2025-12-01"), "Pharmacy"])
    sar = Sarima().fit(Y[[TOTAL]])
    r = sar.fitted[TOTAL]
    examples["sarima_total_full_data"] = {"order": list(r.model.order), "aic": float(r.aic)}
    hw = HoltWinters().fit(Y[[TOTAL]]).fitted[TOTAL]
    examples["holt_winters_total_params"] = {k: float(hw.params[k]) for k in
                                             ["smoothing_level", "smoothing_trend", "smoothing_seasonal",
                                              "damping_trend"]}
    examples["selection"] = res["selection"].to_dict("records")
    examples["pharmacy_metrics"] = res["metrics"][res["metrics"]["series"] == "Pharmacy"].to_dict("records")
    examples["jan2026_base_vs_reconciled"] = {s: {"base": float(f_jan.at[s, "base_forecast"]),
                                                  "reconciled": float(f_jan.at[s, "forecast"]),
                                                  "lower": float(f_jan.at[s, "lower"]),
                                                  "upper": float(f_jan.at[s, "upper"])} for s in f_jan.index}
    examples["sigmas"] = res["sigmas"]
    q = fc[(fc["series"] == TOTAL) & (fc["month"] < pd.Timestamp("2026-04-01"))]
    examples["q1_2026_total"] = {"months": q["forecast"].round(2).tolist(), "sum": float(q["forecast"].sum())}
    examples["backtest_origins_TH01"] = ["Dec 2022", "Dec 2023", "Dec 2024"]
    examples["warnings"] = {k: results[k][0]["warnings"] for k in results}
    examples["environment"] = {"python": platform.python_version(), "platform": platform.platform(),
                               "processor": platform.processor()}
    Path(REPORTS / "worked_examples.json").write_text(json.dumps(examples, indent=2, default=str))
    log(f"All done in {time.perf_counter() - t_all:.0f} s. Results in {REPORTS}")


if __name__ == "__main__":
    main()
