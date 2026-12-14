"""Glue between the forecasting engine and the database.

    execute_run(db_path, run_id)      run the pipeline for a queued run and store the result;
                                      on any error the run is marked failed and the previous
                                      active run is left untouched (NFR4)
    add_new_months(conn, ...)         FR15/FR16: append cleaned new months, compute alerts
                                      against the previous active run, queue a retraining run
"""

import time
import traceback

from db import database as db
from engine.pipeline import append_new_months, compute_alerts, run_pipeline


def execute_run(db_path, run_id, pipeline=run_pipeline, **pipeline_kwargs):
    """Run training for one queued run. Opens its own connection (safe in a background thread).
    Returns True on success, False on failure."""
    conn = db.connect(db_path)
    t0 = time.perf_counter()
    try:
        run = db.get_run(conn, run_id)
        dataset = db.get_dataset(conn, run["dataset_id"])
        db.mark_running(conn, run_id)
        db.audit(conn, "training_started", user_id=run["run_by"],
                 details=f"run {run_id}, dataset {dataset['id']} ({dataset['name']})")
        long = db.get_revenue(conn, dataset["id"])
        result = pipeline(long, dataset["currency"], log=lambda *a: None, **pipeline_kwargs)
        db.save_run_success(conn, run_id, result)
        db.audit(conn, "training_finished", user_id=run["run_by"],
                 details=f"run {run_id} succeeded in {result['timings']['total_s']:.1f} s; now the active run")
        return True
    except Exception as exc:     # any failure: report it, keep the old forecasts
        # The full traceback goes to the server console only; users see a short message.
        traceback.print_exc()
        message = f"Training failed: {type(exc).__name__}: {exc}"
        db.mark_failed(conn, run_id, message, duration_s=time.perf_counter() - t0)
        run = db.get_run(conn, run_id)
        db.audit(conn, "training_failed", user_id=run["run_by"] if run else None,
                 details=f"run {run_id}: {message[:300]}")
        return False
    finally:
        conn.close()


def add_new_months(conn, dataset_id, user_id, new_df, replace=False, ip=None):
    """Append new months to a dataset (FR15) and compute alerts (FR16).

    Raises engine.pipeline.AppendError if the new rows are invalid or months already exist
    (and replace is False). Returns (run_id of the queued retraining run, report, alerts).
    """
    history = db.get_revenue(conn, dataset_id)
    combined, new_rows, report = append_new_months(history, new_df, replace=replace)
    # alerts are computed against the forecasts of the run that is active BEFORE retraining
    previous = db.get_active_run(conn, dataset_id)
    alerts, n_compared = [], 0
    if previous is not None:
        alerts, n_compared = compute_alerts(new_rows, db.get_forecasts(conn, previous["id"]))
    report["alerts_compared"] = n_compared
    report["previous_run_id"] = previous["id"] if previous is not None else None
    db.append_records(conn, dataset_id, new_rows, replaced_months=report["replaced_months"])
    run_id = db.create_run(conn, dataset_id, user_id, trigger="new_months", new_months_report=report, alerts=alerts)
    db.audit(conn, "new_months_added", user_id=user_id, ip=ip,
             details=f"dataset {dataset_id}: {report['months']} month(s) {report['first_month']} to "
                     f"{report['last_month']}; replaced {len(report['replaced_months'])}; run {run_id} queued")
    for a in alerts:
        db.audit(conn, "alert_raised", user_id=user_id, ip=ip,
                 details=f"dataset {dataset_id}: {a['series']} {a['month']:%b %Y} actual {a['actual']:,.0f} is "
                         f"{a['direction']} the 80% range ({a['lower']:,.0f} - {a['upper']:,.0f}), "
                         f"{a['pct_diff']:+.1f}% vs forecast")
    return run_id, report, alerts
