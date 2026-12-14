"""Shared fixtures for the web tests.

A test app with its own temporary instance folder. Training runs synchronously with a
fast model set (seasonal naive + Holt-Winters), because these tests check the web layer,
not model accuracy (that is tested in test_engine.py with all five models).
"""

import re
from pathlib import Path

import pandas as pd
import pytest
from werkzeug.security import generate_password_hash

from app import create_app
from db import database as db
from db.training import add_new_months, execute_run
from engine.models import HoltWinters, SeasonalNaive
from engine.pipeline import load_and_clean

UPLOADS = Path(__file__).resolve().parents[1] / "data" / "uploads"
FAST = {"models": [SeasonalNaive, HoltWinters]}
PASSWORD = "Passw0rd1"
ROLE_USERS = {"admin": "admin1", "finance_manager": "fm1", "budget_analyst": "ba1",
              "head_of_department": "hod_pharmacy", "management": "mgmt1"}


def make_app(tmp_path, **extra):
    cfg = {"INSTANCE_PATH": str(tmp_path), "TRAIN_IN_BACKGROUND": False, "PIPELINE_KWARGS": FAST}
    cfg.update(extra)
    return create_app(cfg)


@pytest.fixture(scope="session")
def seeded(tmp_path_factory):
    """App with one user per role, a trained TH01 dataset (to Dec 2024) to which the shock
    months were added (alerts) and retrained, a 5-department hospital, and a dataset
    without a Pharmacy department."""
    app = make_app(tmp_path_factory.mktemp("instance"))
    conn = db.connect(app.config["DATABASE"])
    ids = {}
    for role, name in ROLE_USERS.items():
        ids[role] = db.create_user(conn, name, f"Test {role}", generate_password_hash(PASSWORD), role,
                                   department="Pharmacy", must_change_password=False)
    ids["hod_lab"] = db.create_user(conn, "hod_lab", "Lab Head", generate_password_hash(PASSWORD),
                                    "head_of_department", department="Laboratory", must_change_password=False)
    fm = ids["finance_manager"]
    long, rep = load_and_clean(UPLOADS / "TH01_upload_to_2024.csv")
    th01 = db.create_dataset(conn, "TH01 teaching hospital", "NGN", fm, long, rep)
    execute_run(app.config["DATABASE"], db.create_run(conn, th01, fm), **FAST)
    run2, _, alerts = add_new_months(conn, th01, fm, pd.read_csv(UPLOADS / "TH01_new_months_2025_shock.csv"))
    execute_run(app.config["DATABASE"], run2, **FAST)
    demo_long, demo_rep = load_and_clean(UPLOADS / "Demo_Hospital_5_depts.csv")
    demo = db.create_dataset(conn, "Demo hospital", "NGN", fm, demo_long, demo_rep)
    no_ph = demo_long[demo_long["department"] != "Pharmacy"]
    no_pharmacy = db.create_dataset(conn, "No pharmacy", "NGN", fm, no_ph, demo_rep)
    conn.close()
    return {"app": app, "ids": ids, "th01": th01, "demo": demo, "no_pharmacy": no_pharmacy,
            "run2": run2, "alerts": alerts}


def csrf_from(html):
    m = re.search(r'name="csrf_token" value="([^"]+)"', html)
    return m.group(1) if m else None


def login(client, username, password=PASSWORD):
    token = csrf_from(client.get("/login").get_data(as_text=True))
    return client.post("/login", data={"username": username, "password": password, "csrf_token": token})


def token(client, url="/account/password"):
    """A valid CSRF token for a logged-in client."""
    return csrf_from(client.get(url).get_data(as_text=True))


def client_for(app, role_or_user):
    c = app.test_client()
    r = login(c, ROLE_USERS.get(role_or_user, role_or_user))
    assert r.status_code == 302, f"login failed for {role_or_user}"
    return c
