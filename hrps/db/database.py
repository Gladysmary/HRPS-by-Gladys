"""Database access layer (plain sqlite3).

Every query uses ? placeholders (parameterised SQL); no SQL is built from user input.
Each function takes an open connection, so the web app (one connection per request)
and the background training thread (its own connection) can both use it.
"""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

SCHEMA = Path(__file__).with_name("schema.sql")
ROLES = ["admin", "finance_manager", "budget_analyst", "head_of_department", "management"]
ROLE_LABELS = {"admin": "Administrator", "finance_manager": "Finance Manager", "budget_analyst": "Budget Analyst",
               "head_of_department": "Head of Department", "management": "Management"}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(path):
    """Open a connection with foreign keys on, rows as dict-like objects, WAL for concurrency."""
    conn = sqlite3.connect(str(path), timeout=30, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA busy_timeout = 30000")
    return conn


def init_db(conn):
    conn.executescript(SCHEMA.read_text(encoding="utf8"))
    conn.commit()


def _json(obj):
    """JSON that also handles numpy numbers, Timestamps and NaN (stored as null)."""
    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if np.isnan(o) else float(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, (pd.Timestamp, datetime)):
            return o.strftime("%Y-%m-%d")
        raise TypeError(type(o))
    return json.dumps(obj, default=default)


def _load(text, default=None):
    return json.loads(text) if text else default


def _month(m):
    return pd.Timestamp(m).strftime("%Y-%m-%d")


# ---------------------------------------------------------------- users

def create_user(conn, username, full_name, password_hash, role, department=None, must_change_password=True):
    if role not in ROLES:
        raise ValueError("unknown role")
    cur = conn.execute(
        "INSERT INTO users (username, full_name, password_hash, role, department, must_change_password, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (username, full_name, password_hash, role, department if role == "head_of_department" else None,
         int(must_change_password), now()))
    conn.commit()
    return cur.lastrowid


def get_user(conn, user_id):
    return conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()


def get_user_by_username(conn, username):
    return conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()


def list_users(conn):
    return conn.execute("SELECT * FROM users ORDER BY username").fetchall()


def update_user(conn, user_id, full_name, role, department, is_active):
    conn.execute("UPDATE users SET full_name = ?, role = ?, department = ?, is_active = ? WHERE id = ?",
                 (full_name, role, department if role == "head_of_department" else None, int(is_active), user_id))
    conn.commit()


def set_password(conn, user_id, password_hash, must_change_password=False):
    conn.execute("UPDATE users SET password_hash = ?, must_change_password = ? WHERE id = ?",
                 (password_hash, int(must_change_password), user_id))
    conn.commit()


def count_active_admins(conn):
    return conn.execute("SELECT COUNT(*) FROM users WHERE role = 'admin' AND is_active = 1").fetchone()[0]


def record_login_failure(conn, user_id, max_failures, lock_minutes):
    """Add one failed log-in; lock the account when the limit is reached. Returns True if now locked."""
    row = conn.execute("SELECT failed_logins FROM users WHERE id = ?", (user_id,)).fetchone()
    failures = row["failed_logins"] + 1
    locked_until = None
    if failures >= max_failures:
        locked_until = (pd.Timestamp.now(tz="UTC") + pd.Timedelta(minutes=lock_minutes)).isoformat(timespec="seconds")
        failures = 0
    conn.execute("UPDATE users SET failed_logins = ?, locked_until = COALESCE(?, locked_until) WHERE id = ?",
                 (failures, locked_until, user_id))
    conn.commit()
    return locked_until is not None


def record_login_success(conn, user_id, session_token):
    """Reset the failure count and store the token of the new session (one session per user)."""
    conn.execute("UPDATE users SET failed_logins = 0, locked_until = NULL, last_login_at = ?, session_token = ? "
                 "WHERE id = ?", (now(), session_token, user_id))
    conn.commit()


def clear_session_token(conn, user_id):
    conn.execute("UPDATE users SET session_token = NULL WHERE id = ?", (user_id,))
    conn.commit()


# ---------------------------------------------------------------- datasets and revenue

def create_dataset(conn, name, currency, uploaded_by, long, report, original_filename=None, stored_file=None):
    """Store a cleaned dataset and its records in one transaction. Returns the dataset id."""
    months = pd.to_datetime(long["month"])
    with conn:
        cur = conn.execute(
            "INSERT INTO datasets (name, currency, uploaded_by, uploaded_at, original_filename, stored_file, "
            "first_month, last_month, n_months, departments_json, cleaning_report_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (name, currency, uploaded_by, now(), original_filename, stored_file, _month(months.min()),
             _month(months.max()), int(months.nunique()), _json(sorted(long["department"].unique().tolist())),
             _json(report)))
        dataset_id = cur.lastrowid
        _insert_records(conn, dataset_id, long)
    return dataset_id


def _insert_records(conn, dataset_id, long):
    conn.executemany("INSERT INTO revenue_records (dataset_id, month, department, revenue) VALUES (?, ?, ?, ?)",
                     [(dataset_id, _month(m), d, float(r))
                      for m, d, r in zip(long["month"], long["department"], long["revenue"])])


def append_records(conn, dataset_id, new_rows, replaced_months=()):
    """Add cleaned new months (FR15); months in replaced_months are deleted first. One transaction."""
    with conn:
        for m in replaced_months:
            conn.execute("DELETE FROM revenue_records WHERE dataset_id = ? AND month = ?", (dataset_id, _month(m)))
        _insert_records(conn, dataset_id, new_rows)
        row = conn.execute("SELECT MIN(month), MAX(month), COUNT(DISTINCT month) FROM revenue_records "
                           "WHERE dataset_id = ?", (dataset_id,)).fetchone()
        conn.execute("UPDATE datasets SET first_month = ?, last_month = ?, n_months = ? WHERE id = ?",
                     (row[0], row[1], row[2], dataset_id))


def get_dataset(conn, dataset_id):
    return conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()


def list_datasets(conn):
    return conn.execute("SELECT d.*, u.username AS uploader FROM datasets d JOIN users u ON u.id = d.uploaded_by "
                        "ORDER BY d.id DESC").fetchall()


def dataset_departments(row):
    return _load(row["departments_json"], [])


def dataset_report(row):
    return _load(row["cleaning_report_json"], {})


def get_revenue(conn, dataset_id):
    """Long table [month, department, revenue] of a dataset."""
    df = pd.read_sql_query("SELECT month, department, revenue FROM revenue_records WHERE dataset_id = ? "
                           "ORDER BY month, department", conn, params=(dataset_id,))
    df["month"] = pd.to_datetime(df["month"])
    return df


# ---------------------------------------------------------------- model runs

def create_run(conn, dataset_id, run_by, trigger="manual", new_months_report=None, alerts=None):
    cur = conn.execute(
        "INSERT INTO model_runs (dataset_id, run_by, trigger, status, queued_at, new_months_report_json, alerts_json) "
        "VALUES (?, ?, ?, 'queued', ?, ?, ?)",
        (dataset_id, run_by, trigger, now(), _json(new_months_report) if new_months_report else None,
         _json(alerts) if alerts is not None else None))
    conn.commit()
    return cur.lastrowid


def mark_running(conn, run_id):
    conn.execute("UPDATE model_runs SET status = 'running', started_at = ? WHERE id = ?", (now(), run_id))
    conn.commit()


def mark_failed(conn, run_id, message, duration_s=None):
    """A failed run never touches the active run or its forecasts (NFR4)."""
    conn.execute("UPDATE model_runs SET status = 'failed', finished_at = ?, error_message = ?, duration_s = ?, "
                 "is_active = 0 WHERE id = ?", (now(), str(message)[:1000], duration_s, run_id))
    conn.commit()


def save_run_success(conn, run_id, result):
    """Store metrics and forecasts of a successful run and make it the active run.

    Everything happens in ONE transaction: if any step fails, nothing is saved and the
    previous active run stays active (NFR4).
    """
    run = conn.execute("SELECT dataset_id FROM model_runs WHERE id = ?", (run_id,)).fetchone()
    m = result["metrics"]
    fc = result["forecasts"]
    with conn:
        conn.executemany(
            "INSERT INTO model_metrics (run_id, model, series, mae, rmse, mape, mase, is_selected) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [(run_id, r.model, r.series, _num(r.MAE), _num(r.RMSE), _num(r.MAPE), _num(r.MASE), int(r.selected))
             for r in m.itertuples(index=False)])
        conn.executemany(
            "INSERT INTO forecasts (run_id, month, series, h, forecast, lower, upper, base_forecast, model) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [(run_id, _month(r.month), r.series, int(r.h), float(r.forecast), float(r.lower), float(r.upper),
              float(r.base_forecast), r.model) for r in fc.itertuples(index=False)])
        conn.execute(
            "UPDATE model_runs SET status = 'succeeded', finished_at = ?, duration_s = ?, reconciliation_method = ?, "
            "chosen_models_json = ?, selection_json = ?, reconciliation_json = ?, warnings_json = ?, "
            "data_last_month = ?, n_origins = ? WHERE id = ?",
            (now(), float(result["timings"]["total_s"]), result["reconciliation_method"], _json(result["selected"]),
             _json(result["selection"].to_dict("records")), _json(result["reconciliation"].to_dict("records")),
             _json(result["warnings"]), _month(result["Y"].index[-1]), int(result["n_origins"]), run_id))
        # switch the active run: old one off, new one on (same transaction)
        conn.execute("UPDATE model_runs SET is_active = 0 WHERE dataset_id = ? AND is_active = 1", (run["dataset_id"],))
        conn.execute("UPDATE model_runs SET is_active = 1 WHERE id = ?", (run_id,))


def _num(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)


def get_run(conn, run_id):
    return conn.execute("SELECT * FROM model_runs WHERE id = ?", (run_id,)).fetchone()


def get_active_run(conn, dataset_id):
    return conn.execute("SELECT * FROM model_runs WHERE dataset_id = ? AND is_active = 1", (dataset_id,)).fetchone()


def list_runs(conn, dataset_id=None):
    if dataset_id is None:
        return conn.execute("SELECT * FROM model_runs ORDER BY id DESC").fetchall()
    return conn.execute("SELECT * FROM model_runs WHERE dataset_id = ? ORDER BY id DESC", (dataset_id,)).fetchall()


def get_forecasts(conn, run_id, series=None):
    q = "SELECT month, series, h, forecast, lower, upper, base_forecast, model FROM forecasts WHERE run_id = ?"
    params = [run_id]
    if series is not None:
        q += " AND series = ?"
        params.append(series)
    df = pd.read_sql_query(q + " ORDER BY series, month", conn, params=params)
    df["month"] = pd.to_datetime(df["month"])
    return df


def get_metrics(conn, run_id):
    return pd.read_sql_query("SELECT model, series, mae, rmse, mape, mase, is_selected FROM model_metrics "
                             "WHERE run_id = ? ORDER BY series, model", conn, params=(run_id,))


def run_json(run, column, default=None):
    return _load(run[column], default)


def list_alerts(conn, dataset_id):
    """All alerts of a dataset (stored on the runs that added new months), newest first."""
    out = []
    for run in conn.execute("SELECT id, queued_at, alerts_json FROM model_runs WHERE dataset_id = ? "
                            "AND alerts_json IS NOT NULL ORDER BY id DESC", (dataset_id,)):
        for a in _load(run["alerts_json"], []):
            out.append(dict(a, run_id=run["id"], raised_at=run["queued_at"]))
    return out


# ---------------------------------------------------------------- audit log

def audit(conn, action, user_id=None, username=None, details=None, ip=None):
    conn.execute("INSERT INTO audit_log (time, user_id, username, action, details, ip) VALUES (?, ?, ?, ?, ?, ?)",
                 (now(), user_id, username, action, details, ip))
    conn.commit()


def list_audit(conn, limit=500, action=None):
    if action:
        return conn.execute("SELECT * FROM audit_log WHERE action = ? ORDER BY id DESC LIMIT ?",
                            (action, limit)).fetchall()
    return conn.execute("SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
