"""Model performance page (FR11, NFR5)."""

from flask import Blueprint, render_template, request

from app.auth import get_db, requires
from app.scope import dataset_or_403, visible_datasets
from db import database as db
from engine.reconcile import METHOD_LABELS

bp = Blueprint("performance", __name__)


@bp.route("/performance")
@requires("view_performance")
def performance():
    datasets = visible_datasets()
    if not datasets:
        return render_template("performance.html", datasets=[], ds=None)
    ds = dataset_or_403(request.args.get("dataset", datasets[0]["id"]))
    conn = get_db()
    run = db.get_active_run(conn, ds["id"])
    ctx = {"datasets": datasets, "ds": ds, "run": run}
    if run is not None:
        metrics = db.get_metrics(conn, run["id"])
        selection = db.run_json(run, "selection_json", [])
        recon = db.run_json(run, "reconciliation_json", [])
        # average MASE per reconciliation method over all series
        summary = {}
        for r in recon:
            summary.setdefault(r["method"], []).append(r["MASE"])
        recon_summary = [{"method": METHOD_LABELS.get(m, m), "key": m,
                          "MASE": sum(v) / len(v) if all(x is not None for x in v) else None}
                         for m, v in summary.items()]
        series_order = [s["series"] for s in selection]
        ctx.update(metrics=metrics, selection=selection, recon=recon, recon_summary=recon_summary,
                   series_order=series_order, method_labels=METHOD_LABELS,
                   warnings=db.run_json(run, "warnings_json", []))
    return render_template("performance.html", **ctx)
