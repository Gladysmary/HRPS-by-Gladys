"""Forecast dashboard (FR9, FR10), chart data endpoint, CSV export and print view (FR12)."""

import csv
import io

import pandas as pd
from flask import Blueprint, Response, g, render_template, request
from jinja2.utils import htmlsafe_json_dumps

from app.auth import client_ip, get_db, requires
from app.scope import allowed_series, dataset_or_403, filter_alerts, is_hod, series_or_403, visible_datasets
from db import database as db
from engine import TOTAL
from engine.cleaning import to_wide_with_total
from engine.pipeline import temporal_view

bp = Blueprint("dashboard", __name__)
PERIODS = ("M", "Q", "A")
HISTORY_SHOWN = {"M": 36, "Q": 12, "A": 6}     # history periods shown on the chart


def period_arg():
    p = request.args.get("period", "M")
    return p if p in PERIODS else "M"


def load(ds):
    """History (wide, with total) and forecasts of the active run, or (None, None, None)."""
    conn = get_db()
    run = db.get_active_run(conn, ds["id"])
    if run is None:
        return None, None, None
    Y = to_wide_with_total(db.get_revenue(conn, ds["id"]))
    return run, Y, db.get_forecasts(conn, run["id"])


def summary_cards(Y, fc, series):
    f = fc[fc["series"] == series].sort_values("h")
    q = temporal_view(Y, f, "Q")
    first_q = q.iloc[0]
    return {
        "next_month": {"label": f.iloc[0]["month"].strftime("%b %Y"), "forecast": f.iloc[0]["forecast"],
                       "lower": f.iloc[0]["lower"], "upper": f.iloc[0]["upper"]},
        "next_quarter": {"label": first_q["period"], "forecast": first_q["forecast"], "lower": first_q["lower"],
                         "upper": first_q["upper"], "status": first_q["status"]},
        "next_12": {"label": f"{f.iloc[0]['month']:%b %Y} – {f.iloc[-1]['month']:%b %Y}",
                    "forecast": f["forecast"].sum(), "lower": f["lower"].sum(), "upper": f["upper"].sum()},
    }


def department_shares(fc, departments):
    sums = fc[fc["series"].isin(departments)].groupby("series")["forecast"].sum()
    total = sums.sum()
    return [{"department": d, "value": float(sums[d]), "share": float(100 * sums[d] / total)}
            for d in sums.sort_values(ascending=False).index]


def history_points(Y, series, period):
    s = Y[series]
    if period == "M":
        h = s.iloc[-HISTORY_SHOWN["M"]:]
        return [(m.strftime("%Y-%m"), float(v)) for m, v in h.items()]
    freq, length = ("Q", 3) if period == "Q" else ("Y", 12)
    grouped = s.groupby(s.index.to_period(freq))
    sums = grouped.sum()[grouped.count() == length]           # complete periods only
    label = (lambda p: f"{p.year}-Q{p.quarter}") if period == "Q" else (lambda p: str(p.year))
    return [(label(p), float(v)) for p, v in sums.iloc[-HISTORY_SHOWN[period]:].items()]


@bp.route("/dashboard")
@requires("view_dashboard")
def dashboard():
    datasets = visible_datasets()
    if not datasets:
        return render_template("dashboard.html", datasets=[], ds=None)
    ds = dataset_or_403(request.args.get("dataset", datasets[0]["id"]))
    series = series_or_403(ds, request.args.get("series"))
    period = period_arg()
    run, Y, fc = load(ds)
    ctx = {"datasets": datasets, "ds": ds, "series": series, "period": period,
           "series_options": allowed_series(ds), "run": run, "highlight": request.args.get("highlight", "")[:7]}
    if run is not None:
        view = temporal_view(Y, fc[fc["series"] == series], period)
        ctx.update(cards=summary_cards(Y, fc, series), table=view.to_dict("records"),
                   model=db.run_json(run, "chosen_models_json", {}).get(series),
                   shares=None if is_hod() else department_shares(fc, db.dataset_departments(ds)),
                   warnings=db.run_json(run, "warnings_json", []))
    return render_template("dashboard.html", **ctx)


def json_response(data):
    """JSON escaped like Jinja's |tojson filter (<, >, &, ' become \\u003c etc.), so a department
    or dataset name can never become HTML or script, wherever the JSON ends up."""
    return Response(htmlsafe_json_dumps(data), mimetype="application/json")


@bp.route("/api/chart")
@requires("view_dashboard")
def chart_data():
    """JSON for the dashboard chart. Same scope checks as the page itself."""
    ds = dataset_or_403(request.args.get("dataset"))
    series = series_or_403(ds, request.args.get("series"))
    period = period_arg()
    run, Y, fc = load(ds)
    if run is None:
        return json_response({"labels": []})
    hist = history_points(Y, series, period)
    view = temporal_view(Y, fc[fc["series"] == series], period)
    labels = [p for p, _ in hist] + list(view["period"])
    n_hist = len(hist)
    alerts = []
    if period == "M":
        alerts = sorted({a["month"][:7] for a in filter_alerts(db.list_alerts(get_db(), ds["id"]))
                         if a["series"] == series})
    out = {
        "labels": labels, "currency": ds["currency"], "series": series,
        "actual": [v for _, v in hist] + [None] * len(view),
        "forecast": [None] * (n_hist - 1) + ([hist[-1][1]] if hist else []) + [float(v) for v in view["forecast"]],
        "lower": [None] * n_hist + [float(v) for v in view["lower"]],
        "upper": [None] * n_hist + [float(v) for v in view["upper"]],
        "alerts": [m for m in alerts if m in labels],
        "shares": None if is_hod() else department_shares(fc, db.dataset_departments(ds)),
    }
    return json_response(out)


def neutralise(value):
    """Stop spreadsheet formula injection: text starting with = + - @ (or tab/CR) gets a leading quote."""
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


def export_rows(ds, period, series_list):
    run, Y, fc = load(ds)
    rows = []
    if run is None:
        return rows
    models = db.run_json(run, "chosen_models_json", {})
    for s in series_list:
        view = temporal_view(Y, fc[fc["series"] == s], period)
        for r in view.itertuples(index=False):
            rows.append({"dataset": ds["name"], "series": s, "period": r.period, "status": r.status,
                         "actual_part": round(r.actual_part, 2), "forecast": round(r.forecast, 2),
                         "lower_80": round(r.lower, 2), "upper_80": round(r.upper, 2),
                         "model": models.get(s, ""), "currency": ds["currency"]})
    return rows


def requested_series(ds):
    """One series if given (scope-checked), otherwise every series the user may see."""
    s = request.args.get("series")
    return [series_or_403(ds, s)] if s else allowed_series(ds)


@bp.route("/export.csv")
@requires("export")
def export_csv():
    ds = dataset_or_403(request.args.get("dataset"))
    series_list = requested_series(ds)
    period = period_arg()
    rows = export_rows(ds, period, series_list)
    buf = io.StringIO()
    fields = ["dataset", "series", "period", "status", "actual_part", "forecast", "lower_80", "upper_80",
              "model", "currency"]
    w = csv.DictWriter(buf, fieldnames=fields)
    w.writeheader()
    for r in rows:
        w.writerow({k: neutralise(v) for k, v in r.items()})
    conn = get_db()
    db.audit(conn, "export", user_id=g.user["id"], username=g.user["username"], ip=client_ip(),
             details=f"dataset {ds['id']}, period {period}, series: {', '.join(series_list)[:300]}")
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename=forecast_dataset{ds['id']}_{period}.csv"})


@bp.route("/print")
@requires("export")
def print_view():
    ds = dataset_or_403(request.args.get("dataset"))
    series_list = requested_series(ds)
    period = period_arg()
    rows = export_rows(ds, period, series_list)
    conn = get_db()
    db.audit(conn, "print", user_id=g.user["id"], username=g.user["username"], ip=client_ip(),
             details=f"dataset {ds['id']}, period {period}, series: {', '.join(series_list)[:300]}")
    run = db.get_active_run(conn, ds["id"])
    groups = {s: [r for r in rows if r["series"] == s] for s in series_list}
    return render_template("print.html", ds=ds, groups=groups, period=period, run=run,
                           generated=pd.Timestamp.now().strftime("%d %b %Y %H:%M"))
