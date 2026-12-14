"""Finance manager pages: upload (FR3-FR6), add new months (FR15), train/retrain (FR7, FR8)."""

import secrets
import threading
from pathlib import Path

import pandas as pd
from flask import (Blueprint, Response, abort, current_app, flash, g, redirect, render_template,
                   request, url_for)
from werkzeug.utils import secure_filename

from app.auth import client_ip, get_db, requires
from app.routes.dashboard import json_response
from app.scope import dataset_or_403
from db import database as db
from db.training import add_new_months, execute_run
from engine.cleaning import MAX_ROWS, clean, validate
from engine.pipeline import AppendError

bp = Blueprint("data", __name__)
CURRENCIES = ["NGN", "USD"]
TEMPLATE_CSV = ("date,department,revenue,payer_type\n"
                "2025-01-01,Pharmacy,38542000,Out-of-pocket\n"
                "2025-01-01,Pharmacy,9120000,NHIA/HMO\n"
                "2025-01-01,Laboratory,21480000,Out-of-pocket\n")


class UploadProblem(Exception):
    pass


def save_and_read_upload(field="file"):
    """Check the uploaded file, store it under a random name outside the static folder and
    read it with pandas (it is only parsed, never executed). Returns (DataFrame, safe name, stored name)."""
    f = request.files.get(field)
    if f is None or not f.filename:
        raise UploadProblem("Choose a CSV file to upload.")
    safe_name = secure_filename(f.filename) or "upload.csv"
    if not safe_name.lower().endswith(".csv"):
        raise UploadProblem("Only .csv files can be uploaded. In Excel use File > Save As > CSV.")
    stored = secrets.token_hex(16) + ".csv"
    path = Path(current_app.config["UPLOAD_FOLDER"]) / stored
    f.save(path)
    try:
        try:
            df = pd.read_csv(path, dtype=str, nrows=MAX_ROWS + 1, encoding="utf-8-sig")
        except UnicodeDecodeError:
            df = pd.read_csv(path, dtype=str, nrows=MAX_ROWS + 1, encoding="latin-1")
    except pd.errors.EmptyDataError:
        path.unlink(missing_ok=True)
        raise UploadProblem("The file is empty.")
    except (pd.errors.ParserError, ValueError):
        path.unlink(missing_ok=True)
        raise UploadProblem("The file could not be read as a CSV table. Check that it is saved as CSV.")
    return df, safe_name, stored, path


def start_run(run_id):
    """Run training in a background thread (or directly in tests)."""
    kwargs = current_app.config["PIPELINE_KWARGS"]
    path = current_app.config["DATABASE"]
    if current_app.config["TRAIN_IN_BACKGROUND"]:
        threading.Thread(target=execute_run, args=(path, run_id), kwargs=kwargs, daemon=True).start()
    else:
        execute_run(path, run_id, **kwargs)


def busy_run(conn, dataset_id):
    return conn.execute("SELECT id FROM model_runs WHERE dataset_id = ? AND status IN ('queued', 'running')",
                        (dataset_id,)).fetchone()


@bp.route("/template.csv")
@requires("upload")
def template():
    return Response(TEMPLATE_CSV, mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=revenue_template.csv"})


@bp.route("/upload", methods=["GET", "POST"])
@requires("upload")
def upload():
    if request.method == "GET":
        return render_template("upload.html", currencies=CURRENCIES, form={})
    conn = get_db()
    form = {"name": request.form.get("name", "").strip()[:100], "currency": request.form.get("currency", "")}
    errors = []
    if not form["name"]:
        errors.append("Enter a name for the dataset.")
    if form["currency"] not in CURRENCIES:
        errors.append("Choose the currency of the revenue figures (NGN or USD).")
    df = None
    if not errors:
        try:
            df, safe_name, stored, path = save_and_read_upload()
        except UploadProblem as e:
            errors.append(str(e))
    if df is not None:
        v = validate(df)
        if not v.ok:
            errors.extend(v.errors)
            path.unlink(missing_ok=True)          # rejected files are not kept
    if errors:
        db.audit(conn, "upload_rejected", user_id=g.user["id"], username=g.user["username"], ip=client_ip(),
                 details=f"dataset '{form['name']}': " + " | ".join(errors)[:500])
        return render_template("upload.html", currencies=CURRENCIES, form=form, errors=errors), 400
    long, report = clean(v.data, v.has_payer)
    ds = db.create_dataset(conn, form["name"], form["currency"], g.user["id"], long, report, safe_name, stored)
    db.audit(conn, "upload", user_id=g.user["id"], username=g.user["username"], ip=client_ip(),
             details=f"dataset {ds} '{form['name']}' ({form['currency']}), file {safe_name}: {report['rows_in']} rows, "
                     f"{report['months']} months, {len(report['departments'])} departments; "
                     f"{report['duplicates_removed']} duplicates removed, {report['values_filled']} values filled, "
                     f"{report['outliers_replaced'] + report['nonpositive_replaced']} outliers replaced")
    flash("The file was uploaded and cleaned. Check the cleaning report, then start training.", "success")
    return redirect(url_for("data.dataset_detail", dataset_id=ds))


@bp.route("/datasets")
@requires("upload")
def datasets():
    conn = get_db()
    rows = db.list_datasets(conn)
    active = {r["id"]: db.get_active_run(conn, r["id"]) for r in rows}
    return render_template("datasets.html", datasets=rows, active=active)


@bp.route("/datasets/<int:dataset_id>")
@requires("upload")
def dataset_detail(dataset_id):
    ds = dataset_or_403(dataset_id)
    conn = get_db()
    return render_template("dataset_detail.html", ds=ds, report=db.dataset_report(ds),
                           departments=db.dataset_departments(ds), runs=db.list_runs(conn, dataset_id),
                           busy=busy_run(conn, dataset_id))


@bp.route("/train", methods=["GET", "POST"])
@requires("train")
def train():
    conn = get_db()
    if request.method == "POST":
        ds = dataset_or_403(request.form.get("dataset_id"))
        if busy_run(conn, ds["id"]):
            flash("A training run for this dataset is already queued or running.", "error")
            return redirect(url_for("data.train"))
        run_id = db.create_run(conn, ds["id"], g.user["id"], trigger="manual")
        db.audit(conn, "training_queued", user_id=g.user["id"], username=g.user["username"], ip=client_ip(),
                 details=f"run {run_id} for dataset {ds['id']} ({ds['name']})")
        start_run(run_id)
        return redirect(url_for("data.run_status", run_id=run_id))
    rows = db.list_datasets(conn)
    return render_template("train.html", datasets=rows, runs=db.list_runs(conn)[:30],
                           names={r["id"]: r["name"] for r in rows},
                           selected=request.args.get("dataset", type=int))


@bp.route("/runs/<int:run_id>")
@requires("train")
def run_status(run_id):
    run = db.get_run(get_db(), run_id)
    if run is None:
        abort(404)
    ds = dataset_or_403(run["dataset_id"])
    return render_template("run_status.html", run=run, ds=ds)


@bp.route("/runs/<int:run_id>/status.json")
@requires("train")
def run_status_json(run_id):
    run = db.get_run(get_db(), run_id)
    if run is None:
        abort(404)
    dataset_or_403(run["dataset_id"])
    return json_response({"id": run["id"], "status": run["status"], "error": run["error_message"],
                    "duration_s": run["duration_s"], "is_active": bool(run["is_active"]),
                    "dashboard_url": url_for("dashboard.dashboard", dataset=run["dataset_id"])})


@bp.route("/new-months", methods=["GET", "POST"])
@requires("add_months")
def new_months():
    conn = get_db()
    rows = db.list_datasets(conn)
    if request.method == "GET":
        return render_template("new_months.html", datasets=rows, form={})
    form = {"dataset_id": request.form.get("dataset_id", type=int), "replace": request.form.get("replace") == "on"}
    ds = dataset_or_403(form["dataset_id"])
    errors, existing = [], []
    if busy_run(conn, ds["id"]):
        errors.append("A training run for this dataset is still queued or running. Wait for it to finish.")
    df = None
    if not errors:
        try:
            df, safe_name, stored, path = save_and_read_upload()
        except UploadProblem as e:
            errors.append(str(e))
    if df is not None:
        try:
            run_id, report, alerts = add_new_months(conn, ds["id"], g.user["id"], df, replace=form["replace"],
                                                    ip=client_ip())
        except AppendError as e:
            errors.extend(e.messages)
            existing = e.existing_months
            path.unlink(missing_ok=True)
    if errors:
        db.audit(conn, "new_months_rejected", user_id=g.user["id"], username=g.user["username"], ip=client_ip(),
                 details=f"dataset {ds['id']}: " + " | ".join(errors)[:500])
        return render_template("new_months.html", datasets=rows, form=form, errors=errors,
                               existing=existing), 400
    start_run(run_id)
    return render_template("new_months_result.html", ds=ds, report=report, alerts=alerts, run_id=run_id)
