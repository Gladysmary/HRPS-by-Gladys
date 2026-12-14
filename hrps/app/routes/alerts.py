"""Revenue alerts (FR16): actual revenue outside the 80% range of the previous forecast."""

from flask import Blueprint, g, render_template, request

from app.auth import can, get_db, requires
from app.scope import allowed_series, dataset_or_403, filter_alerts, series_or_403, visible_datasets
from db import database as db

bp = Blueprint("alerts", __name__)


def current_alert_count(user):
    """Badge count: alerts from the most recent add-new-months run of each visible dataset."""
    conn = get_db()
    total = 0
    for ds in visible_datasets(user):
        row = conn.execute("SELECT id FROM model_runs WHERE dataset_id = ? AND alerts_json IS NOT NULL "
                           "ORDER BY id DESC LIMIT 1", (ds["id"],)).fetchone()
        if row:
            total += len(filter_alerts([a for a in db.list_alerts(conn, ds["id"]) if a["run_id"] == row["id"]],
                                       user))
    return total


@bp.app_context_processor
def alert_badge():
    user = g.get("user")
    if user is None or not can("view_alerts", user) or user["must_change_password"]:
        return {"alert_count": 0}
    return {"alert_count": current_alert_count(user)}


@bp.route("/alerts")
@requires("view_alerts")
def alerts():
    datasets = visible_datasets()
    if not datasets:
        return render_template("alerts.html", datasets=[], ds=None)
    ds = dataset_or_403(request.args.get("dataset", datasets[0]["id"]))
    series = request.args.get("series") or None
    if series:
        series = series_or_403(ds, series)
    items = filter_alerts(db.list_alerts(get_db(), ds["id"]))
    if series:
        items = [a for a in items if a["series"] == series]
    return render_template("alerts.html", datasets=datasets, ds=ds, alerts=items, series=series,
                           series_options=allowed_series(ds))
