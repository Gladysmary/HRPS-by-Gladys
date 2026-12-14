"""Phase 3 tests: database schema, storage, run activation rules (NFR4), audit log."""

import sqlite3
from pathlib import Path

import pandas as pd
import pytest
from werkzeug.security import check_password_hash, generate_password_hash

from db import database as db
from db.training import add_new_months, execute_run
from engine.models import HoltWinters, SeasonalNaive
from engine.pipeline import AppendError, load_and_clean, run_pipeline

UPLOADS = Path(__file__).resolve().parents[1] / "data" / "uploads"
FAST = dict(models=[SeasonalNaive, HoltWinters])


def path_of(conn):
    """File path of an open connection (the training thread opens its own connection)."""
    return conn.execute("PRAGMA database_list").fetchone()[2]


@pytest.fixture
def conn(tmp_path):
    path = tmp_path / "test.db"
    c = db.connect(path)
    db.init_db(c)
    yield c
    c.close()


@pytest.fixture
def setup(conn):
    """A finance manager and the 5-department demo dataset."""
    uid = db.create_user(conn, "fm", "Finance Manager", generate_password_hash("Secret123"), "finance_manager")
    long, report = load_and_clean(UPLOADS / "Demo_Hospital_5_depts.csv")
    ds = db.create_dataset(conn, "Demo", "NGN", uid, long, report, "Demo_Hospital_5_depts.csv", "abc123.csv")
    return uid, ds, long


def test_seven_tables(conn):
    names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' "
                                        "AND name NOT LIKE 'sqlite_%'")}
    assert names == {"users", "datasets", "revenue_records", "model_runs", "model_metrics", "forecasts", "audit_log"}


def test_password_stored_as_salted_hash(conn):
    db.create_user(conn, "a1", "A", generate_password_hash("Secret123"), "admin")
    db.create_user(conn, "a2", "B", generate_password_hash("Secret123"), "admin")
    h1, h2 = [r[0] for r in conn.execute("SELECT password_hash FROM users ORDER BY id")]
    assert "Secret123" not in h1 and h1 != h2                     # salted: same password, different hash
    assert check_password_hash(h1, "Secret123")
    dump = "\n".join(conn.iterdump())
    assert "Secret123" not in dump                                # nowhere in the database


def test_head_of_department_needs_department(conn):
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO users (username, full_name, password_hash, role, created_at) "
                     "VALUES ('h', 'H', 'x', 'head_of_department', 'now')")
    uid = db.create_user(conn, "hod", "H", "x", "head_of_department", department="Pharmacy")
    assert db.get_user(conn, uid)["department"] == "Pharmacy"


def test_usernames_unique_case_insensitive(conn):
    db.create_user(conn, "Ada", "A", "x", "management")
    with pytest.raises(sqlite3.IntegrityError):
        db.create_user(conn, "ada", "B", "x", "management")


def test_sql_injection_string_is_just_data(conn):
    db.create_user(conn, "real", "R", "x", "management")
    assert db.get_user_by_username(conn, "' OR '1'='1") is None
    assert db.get_user_by_username(conn, "real' --") is None


def test_dataset_round_trip(conn, setup):
    uid, ds, long = setup
    row = db.get_dataset(conn, ds)
    assert row["currency"] == "NGN" and row["n_months"] == 48
    assert db.dataset_departments(row) == sorted(long["department"].unique())
    assert db.dataset_report(row)["rows_in"] == 240
    back = db.get_revenue(conn, ds)
    pd.testing.assert_frame_equal(back.reset_index(drop=True),
                                  long.sort_values(["month", "department"]).reset_index(drop=True),
                                  check_dtype=False)


def test_revenue_records_primary_key_and_positive(conn, setup):
    uid, ds, long = setup
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO revenue_records VALUES (?, '2022-01-01', 'Dental', 5)", (ds,))
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO revenue_records VALUES (?, '2030-01-01', 'Dental', 0)", (ds,))


def test_successful_run_becomes_active(conn, setup):
    uid, ds, long = setup
    run = db.create_run(conn, ds, uid)
    assert db.get_active_run(conn, ds) is None                    # queued is not active
    assert execute_run(path_of(conn), run, **FAST)
    r = db.get_active_run(conn, ds)
    assert r["id"] == run and r["status"] == "succeeded" and r["reconciliation_method"] == "wls_struct"
    assert len(db.get_forecasts(conn, run)) == 12 * 6
    assert len(db.get_metrics(conn, run)) == 2 * 6
    assert set(db.run_json(r, "chosen_models_json")) == {"Hospital total", *long["department"].unique()}


def test_failed_run_keeps_previous_active_run(conn, setup):
    uid, ds, long = setup
    good = db.create_run(conn, ds, uid)
    execute_run(path_of(conn), good, **FAST)
    before = db.get_forecasts(conn, good)

    def broken_pipeline(*a, **k):
        raise RuntimeError("simulated failure")
    bad = db.create_run(conn, ds, uid)
    assert execute_run(path_of(conn), bad, pipeline=broken_pipeline) is False
    r = db.get_run(conn, bad)
    assert r["status"] == "failed" and "simulated failure" in r["error_message"] and r["is_active"] == 0
    assert db.get_active_run(conn, ds)["id"] == good
    pd.testing.assert_frame_equal(db.get_forecasts(conn, good), before)
    actions = [a["action"] for a in db.list_audit(conn)]
    assert "training_failed" in actions and "training_finished" in actions


def test_failure_while_saving_rolls_back(conn, setup):
    """If storing the results fails half-way, nothing of the new run is saved."""
    uid, ds, long = setup
    good = db.create_run(conn, ds, uid)
    execute_run(path_of(conn), good, **FAST)

    def nan_pipeline(long, currency, **kw):
        res = run_pipeline(long, currency, **kw)
        res["forecasts"].loc[5, "lower"] = float("nan")           # NOT NULL fails while saving
        return res
    bad = db.create_run(conn, ds, uid)
    assert execute_run(path_of(conn), bad, pipeline=nan_pipeline, **FAST) is False
    assert db.get_active_run(conn, ds)["id"] == good
    assert conn.execute("SELECT COUNT(*) FROM model_metrics WHERE run_id = ?", (bad,)).fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM forecasts WHERE run_id = ?", (bad,)).fetchone()[0] == 0


def test_only_one_active_run_and_only_if_succeeded(conn, setup):
    uid, ds, long = setup
    r1, r2 = db.create_run(conn, ds, uid), db.create_run(conn, ds, uid)
    with pytest.raises(sqlite3.IntegrityError):                   # queued run cannot be active
        conn.execute("UPDATE model_runs SET is_active = 1 WHERE id = ?", (r1,))
    conn.execute("UPDATE model_runs SET status = 'succeeded' WHERE id IN (?, ?)", (r1, r2))
    conn.execute("UPDATE model_runs SET is_active = 1 WHERE id = ?", (r1,))
    with pytest.raises(sqlite3.IntegrityError):                   # second active run
        conn.execute("UPDATE model_runs SET is_active = 1 WHERE id = ?", (r2,))


def test_audit_log_cannot_be_changed_or_deleted(conn):
    db.audit(conn, "login_success", username="x", ip="127.0.0.1")
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("UPDATE audit_log SET action = 'nothing'")
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("DELETE FROM audit_log")
    row = db.list_audit(conn)[0]
    assert row["action"] == "login_success" and row["ip"] == "127.0.0.1" and row["time"]


def test_add_new_months_stores_rows_alerts_and_queues_run(conn):
    uid = db.create_user(conn, "fm", "F", "x", "finance_manager")
    long, report = load_and_clean(UPLOADS / "TH01_upload_to_2024.csv")
    ds = db.create_dataset(conn, "TH01", "NGN", uid, long, report)
    first = db.create_run(conn, ds, uid)
    execute_run(path_of(conn), first, **FAST)

    new = pd.read_csv(UPLOADS / "TH01_new_months_2025_shock.csv")
    run_id, rep, alerts = add_new_months(conn, ds, uid, new)
    assert db.get_dataset(conn, ds)["n_months"] == 120
    assert rep["previous_run_id"] == first and rep["alerts_compared"] == 108
    stored = db.list_alerts(conn, ds)
    assert len(stored) == len(alerts) > 0
    hits = {(a["series"], a["month"]) for a in stored}
    assert ("Pharmacy", "2025-03-01") in hits and ("Hospital total", "2025-04-01") in hits
    assert db.get_run(conn, run_id)["status"] == "queued"
    assert db.get_active_run(conn, ds)["id"] == first             # still the old run until retrained
    assert sum(a["action"] == "alert_raised" for a in db.list_audit(conn)) == len(alerts)

    with pytest.raises(AppendError, match="already exist"):       # same months again
        add_new_months(conn, ds, uid, new)
    assert execute_run(path_of(conn), run_id, **FAST)
    assert db.get_active_run(conn, ds)["id"] == run_id
    assert db.get_forecasts(conn, run_id)["month"].min() == pd.Timestamp("2026-01-01")
