"""Phase 4 tests: role x route permissions (Table 3.6), HOD isolation, pages, upload,
add new months and alerts through the web interface (FR1-FR16)."""

import io

import pandas as pd
import pytest

from db import database as db
from engine import TOTAL
from tests.conftest import FAST, ROLE_USERS, UPLOADS, client_for, login, make_app, token

ROLES = list(ROLE_USERS)
FM, BA, HOD, MG, AD = "finance_manager", "budget_analyst", "head_of_department", "management", "admin"
DASH = (FM, BA, MG, HOD)


def routes(s):
    """Every route of the app: (method, url, roles allowed by Table 3.6)."""
    d, ids, run = s["th01"], s["ids"], s["run2"]
    return [
        ("GET", "/", ROLES),
        ("GET", "/account/password", ROLES),
        ("POST", "/account/password", ROLES),
        ("POST", "/logout", ROLES),
        ("GET", "/admin/users", (AD,)),
        ("GET", "/admin/users/new", (AD,)),
        ("POST", "/admin/users/new", (AD,)),
        ("GET", f"/admin/users/{ids[BA]}", (AD,)),
        ("POST", f"/admin/users/{ids[BA]}", (AD,)),
        ("GET", "/admin/audit", (AD,)),
        ("GET", "/upload", (FM,)),
        ("POST", "/upload", (FM,)),
        ("GET", "/template.csv", (FM,)),
        ("GET", "/datasets", (FM,)),
        ("GET", f"/datasets/{d}", (FM,)),
        ("GET", "/train", (FM,)),
        ("POST", "/train", (FM,)),
        ("GET", f"/runs/{run}", (FM,)),
        ("GET", f"/runs/{run}/status.json", (FM,)),
        ("GET", "/new-months", (FM,)),
        ("POST", "/new-months", (FM,)),
        ("GET", f"/dashboard?dataset={d}", DASH),
        ("GET", f"/api/chart?dataset={d}&series=Pharmacy", DASH),
        ("GET", f"/alerts?dataset={d}", DASH),
        ("GET", f"/performance?dataset={d}", (FM, BA)),
        ("GET", f"/export.csv?dataset={d}", (FM, BA, HOD)),
        ("GET", f"/print?dataset={d}", (FM, BA, HOD)),
    ]


def test_route_list_covers_every_endpoint(seeded):
    app = seeded["app"]
    listed = {(m, u.split("?")[0]) for m, u, _ in routes(seeded)}
    adapter = app.url_map.bind("localhost")
    endpoints = set()
    for m, u in listed:
        endpoints.add(adapter.match(u, method=m)[0])
    all_endpoints = {r.endpoint for r in app.url_map.iter_rules()} - {"static", "auth.login"}
    assert endpoints == all_endpoints, f"routes missing from the matrix: {all_endpoints - endpoints}"


def test_every_route_has_a_role_decorator(seeded):
    app = seeded["app"]
    for endpoint, view in app.view_functions.items():
        if endpoint in ("static", "auth.login"):
            continue
        assert hasattr(view, "required_roles"), f"{endpoint} has no @requires decorator"


def test_route_without_decorator_is_denied(tmp_path):
    """Deny by default: a route someone forgot to protect returns 403."""
    from tests.conftest import PASSWORD
    from werkzeug.security import generate_password_hash
    app = make_app(tmp_path)
    app.add_url_rule("/forgotten", "forgotten", lambda: "secret data")
    conn = db.connect(app.config["DATABASE"])
    db.create_user(conn, "u", "U", generate_password_hash(PASSWORD), FM, must_change_password=False)
    c = app.test_client()
    assert c.get("/forgotten").status_code == 403          # not even logged in
    login(c, "u")
    r = c.get("/forgotten")
    assert r.status_code == 403 and b"secret data" not in r.data


@pytest.mark.parametrize("role", ROLES)
def test_role_route_matrix(seeded, role):
    """Each role gets exactly the access of Table 3.6: allowed routes do not return 403,
    all others do."""
    app = seeded["app"]
    for method, url, allowed in routes(seeded):
        if url == "/logout":
            continue                                       # tested separately (ends the session)
        c = client_for(app, role)
        data = {"csrf_token": token(c)} if method == "POST" else None
        if method == "POST" and url in ("/train", "/new-months"):
            data["dataset_id"] = "999999"                 # must not start real work here
        r = c.open(url, method=method, data=data)
        if role in allowed:
            assert r.status_code != 403, f"{role} should reach {method} {url}"
            assert r.status_code < 500
        else:
            assert r.status_code == 403, f"{role} must get 403 for {method} {url}, got {r.status_code}"


def test_logged_out_user_is_sent_to_login(seeded):
    c = seeded["app"].test_client()
    for method, url, _ in routes(seeded):
        if method == "GET":
            r = c.get(url)
            assert r.status_code == 302 and "/login" in r.headers["Location"], url


# ---------------------------------------------------------------- HOD isolation (FR10)

@pytest.mark.parametrize("url", [
    "/dashboard?dataset={d}&series=Hospital%20total",
    "/dashboard?dataset={d}&series=Laboratory",
    "/api/chart?dataset={d}&series=Laboratory",
    "/api/chart?dataset={d}&series=Hospital%20total",
    "/export.csv?dataset={d}&series=Laboratory",
    "/export.csv?dataset={d}&series=Hospital%20total",
    "/print?dataset={d}&series=Surgery/Theatre",
    "/alerts?dataset={d}&series=Hospital%20total",
    "/dashboard?dataset={np}",
    "/export.csv?dataset={np}",
    "/api/chart?dataset={np}&series=Laboratory",
])
def test_hod_url_tampering_gets_403(seeded, url):
    c = client_for(seeded["app"], HOD)
    r = c.get(url.format(d=seeded["th01"], np=seeded["no_pharmacy"]))
    assert r.status_code == 403
    assert b"Surgery" not in r.data and b"Laboratory" not in r.data


def test_hod_sees_only_own_department(seeded):
    c = client_for(seeded["app"], HOD)
    d = seeded["th01"]
    page = c.get(f"/dashboard?dataset={d}").get_data(as_text=True)
    assert "Pharmacy" in page
    for other in ["Laboratory", "Surgery/Theatre", "Emergency", TOTAL]:
        assert other not in page
    chart = c.get(f"/api/chart?dataset={d}").get_json()
    assert chart["series"] == "Pharmacy" and chart["shares"] is None
    csv = pd.read_csv(io.StringIO(c.get(f"/export.csv?dataset={d}").get_data(as_text=True)))
    assert set(csv["series"]) == {"Pharmacy"}
    # the dataset without a Pharmacy department is not even offered
    assert "No pharmacy" not in page


def test_hod_sees_only_own_alerts(seeded):
    alerts_all = seeded["alerts"]
    assert {a["series"] for a in alerts_all} > {"Pharmacy"}           # other series have alerts too
    page = client_for(seeded["app"], HOD).get(f"/alerts?dataset={seeded['th01']}").get_data(as_text=True)
    rows = [line for line in page.splitlines() if line.strip().startswith("<tr><td>")]
    assert rows and all("<tr><td>Pharmacy</td>" in r for r in rows)
    assert "check this" in page


def test_hod_for_laboratory_sees_only_laboratory(seeded):
    c = client_for(seeded["app"], "hod_lab")
    page = c.get(f"/dashboard?dataset={seeded['th01']}").get_data(as_text=True)
    assert "Laboratory" in page and "Pharmacy" not in page
    assert c.get(f"/api/chart?dataset={seeded['th01']}&series=Pharmacy").status_code == 403


# ---------------------------------------------------------------- pages and content

def test_dashboard_parts(seeded):
    c = client_for(seeded["app"], FM)
    d = seeded["th01"]
    for period in ("M", "Q", "A"):
        page = c.get(f"/dashboard?dataset={d}&period={period}").get_data(as_text=True)
        for text in ["Next month", "Next quarter", "Next 12 months", "forecast-chart", "share-chart",
                     "Forecast table", "Export CSV", "₦"]:
            assert text in page, (period, text)
    chart = c.get(f"/api/chart?dataset={d}&series={TOTAL}&period=M").get_json()
    n = len(chart["labels"])
    assert len(chart["actual"]) == len(chart["forecast"]) == len(chart["lower"]) == n
    assert sum(v is not None for v in chart["lower"]) == 12
    assert abs(sum(s["share"] for s in chart["shares"]) - 100) < 1e-6
    assert "2025-03" in chart["alerts"] and "2025-04" in chart["alerts"]   # alert months marked


def test_management_dashboard_has_no_export(seeded):
    page = client_for(seeded["app"], MG).get(f"/dashboard?dataset={seeded['th01']}").get_data(as_text=True)
    assert "Next month" in page and "Export CSV" not in page


def test_alert_links_to_marked_chart(seeded):
    c = client_for(seeded["app"], FM)
    page = c.get(f"/alerts?dataset={seeded['th01']}&series=Pharmacy").get_data(as_text=True)
    assert "highlight=2025-03" in page
    dash = c.get(f"/dashboard?dataset={seeded['th01']}&series=Pharmacy&period=M&highlight=2025-03").get_data(as_text=True)
    assert 'data-highlight="2025-03"' in dash


def test_alert_badge_in_menu(seeded):
    fm = client_for(seeded["app"], FM).get("/dashboard").get_data(as_text=True)
    hod = client_for(seeded["app"], HOD).get("/dashboard").get_data(as_text=True)
    n_all = len(seeded["alerts"])
    n_ph = sum(a["series"] == "Pharmacy" for a in seeded["alerts"])
    assert f'<span class="badge" title="Alerts from the latest new months">{n_all}</span>' in fm
    assert f'<span class="badge" title="Alerts from the latest new months">{n_ph}</span>' in hod


def test_performance_page(seeded):
    page = client_for(seeded["app"], BA).get(f"/performance?dataset={seeded['th01']}").get_data(as_text=True)
    for text in ["Chosen model per series", "Seasonal naive MASE", "Beats the baseline", "✓ chosen",
                 "WLS (structural scaling)", "Bottom-up", "OLS", "MAPE"]:
        assert text in page


def test_export_and_print(seeded):
    c = client_for(seeded["app"], BA)
    csv = pd.read_csv(io.StringIO(c.get(f"/export.csv?dataset={seeded['th01']}&period=Q").get_data(as_text=True)))
    assert set(csv["series"]) == {TOTAL, "Emergency (A&E)", "Inpatient/Wards", "Laboratory", "Maternity/O&G",
                                  "Outpatient/Consult", "Pharmacy", "Radiology/Imaging", "Surgery/Theatre"}
    assert (csv["lower_80"] <= csv["forecast"]).all() and (csv["forecast"] <= csv["upper_80"]).all()
    page = c.get(f"/print?dataset={seeded['th01']}&period=A").get_data(as_text=True)
    assert "Revenue forecast report" in page and "print.js" in page


# ---------------------------------------------------------------- upload (FR3-FR6)

def upload(c, filename, data, name="Test dataset", currency="NGN"):
    return c.post("/upload", data={"csrf_token": token(c), "name": name, "currency": currency,
                                   "file": (io.BytesIO(data), filename)}, content_type="multipart/form-data")


@pytest.mark.parametrize("bad, message", [
    ("bad_missing_column.csv", "Missing required column"),
    ("bad_invalid_dates.csv", "could not be read"),
    ("bad_non_numeric_revenue.csv", "not numbers"),
    ("bad_only_24_months.csv", "at least 36"),
])
def test_upload_validation_errors_show_message_and_template(seeded, bad, message):
    c = client_for(seeded["app"], FM)
    r = upload(c, bad, (UPLOADS / bad).read_bytes())
    page = r.get_data(as_text=True)
    assert r.status_code == 400 and message in page and "/template.csv" in page


def test_upload_success_shows_cleaning_report(seeded):
    c = client_for(seeded["app"], FM)
    r = upload(c, "TH01_raw_upload.csv", (UPLOADS / "TH01_raw_upload.csv").read_bytes(), name="TH01 raw")
    assert r.status_code == 302
    page = c.get(r.headers["Location"]).get_data(as_text=True)
    assert "Cleaning report" in page and "Duplicate rows removed" in page
    assert "outlier replaced with local median" in page and "Start training" in page
    conn = db.connect(seeded["app"].config["DATABASE"])
    row = conn.execute("SELECT * FROM datasets WHERE name = 'TH01 raw'").fetchone()
    assert db.dataset_report(row)["outliers_replaced"] == 4
    stored = seeded["app"].config["UPLOAD_FOLDER"] + "/" + row["stored_file"]
    assert row["stored_file"] != "TH01_raw_upload.csv" and pd.read_csv(stored).shape[0] == 2884


def test_template_download(seeded):
    r = client_for(seeded["app"], FM).get("/template.csv")
    assert r.mimetype == "text/csv" and r.get_data(as_text=True).startswith("date,department,revenue,payer_type")


def test_train_from_web_makes_run_active(seeded):
    app = seeded["app"]
    c = client_for(app, FM)
    r = c.post("/train", data={"csrf_token": token(c), "dataset_id": seeded["demo"]})
    assert r.status_code == 302
    status = c.get(r.headers["Location"].replace(r.headers["Location"].split("/runs/")[0], "") + "/status.json").get_json()
    assert status["status"] == "succeeded" and status["is_active"]
    conn = db.connect(app.config["DATABASE"])
    assert db.get_active_run(conn, seeded["demo"])["id"] == status["id"]


def test_failed_run_from_web_keeps_old_active_run(tmp_path):
    from engine.models import Forecaster
    from tests.conftest import PASSWORD
    from werkzeug.security import generate_password_hash

    class Broken(Forecaster):
        name = "Broken"

        def fit(self, Y, exog=None):
            raise RuntimeError("simulated model crash")

    app = make_app(tmp_path)
    conn = db.connect(app.config["DATABASE"])
    fm = db.create_user(conn, "fm", "F", generate_password_hash(PASSWORD), FM, must_change_password=False)
    long, rep = __import__("engine.pipeline", fromlist=["x"]).load_and_clean(UPLOADS / "Demo_Hospital_5_depts.csv")
    ds = db.create_dataset(conn, "Demo", "NGN", fm, long, rep)
    c = client_for(app, "fm")
    c.post("/train", data={"csrf_token": token(c), "dataset_id": ds})
    good = db.get_active_run(conn, ds)["id"]
    before = db.get_forecasts(conn, good)
    app.config["PIPELINE_KWARGS"] = {"models": [Broken]}
    r = c.post("/train", data={"csrf_token": token(c), "dataset_id": ds})
    page = c.get(r.headers["Location"]).get_data(as_text=True)
    assert "failed" in page and "simulated model crash" in page and "stay in use" in page
    assert "Traceback" not in page
    assert db.get_active_run(conn, ds)["id"] == good
    pd.testing.assert_frame_equal(db.get_forecasts(conn, good), before)


# ---------------------------------------------------------------- add new months + alerts (FR15, FR16)

@pytest.fixture
def fresh(tmp_path):
    """A fresh app with TH01 trained to Dec 2024 (fast models)."""
    from tests.conftest import PASSWORD
    from werkzeug.security import generate_password_hash
    from db.training import execute_run
    from engine.pipeline import load_and_clean
    app = make_app(tmp_path)
    conn = db.connect(app.config["DATABASE"])
    fm = db.create_user(conn, "fm", "F", generate_password_hash(PASSWORD), FM, must_change_password=False)
    db.create_user(conn, "hod", "H", generate_password_hash(PASSWORD), HOD, department="Pharmacy",
                   must_change_password=False)
    long, rep = load_and_clean(UPLOADS / "TH01_upload_to_2024.csv")
    ds = db.create_dataset(conn, "TH01", "NGN", fm, long, rep)
    execute_run(app.config["DATABASE"], db.create_run(conn, ds, fm), **FAST)
    return app, conn, ds


def add_months(c, ds, filename, replace=False):
    data = {"csrf_token": token(c), "dataset_id": ds,
            "file": (io.BytesIO((UPLOADS / filename).read_bytes()), filename)}
    if replace:
        data["replace"] = "on"
    return c.post("/new-months", data=data, content_type="multipart/form-data")


def test_append_2025_months_through_web(fresh):
    app, conn, ds = fresh
    old = db.get_active_run(conn, ds)["id"]
    c = client_for(app, "fm")
    r = add_months(c, ds, "TH01_new_months_2025.csv")
    page = r.get_data(as_text=True)
    assert r.status_code == 200 and "12 month(s) added" in page and "Cleaning report for the new rows" in page
    assert db.get_dataset(conn, ds)["n_months"] == 120
    new_run = db.get_active_run(conn, ds)
    assert new_run["id"] != old and new_run["trigger"] == "new_months"     # retrained automatically
    assert new_run["data_last_month"] == "2025-12-01"


def test_duplicate_months_rejected_unless_confirmed(fresh):
    app, conn, ds = fresh
    c = client_for(app, "fm")
    add_months(c, ds, "TH01_new_months_2025.csv")
    r = add_months(c, ds, "TH01_new_months_2025.csv")
    assert r.status_code == 400 and "already exist" in r.get_data(as_text=True)
    r = add_months(c, ds, "TH01_new_months_2025.csv", replace=True)
    assert r.status_code == 200 and "Replaced" in r.get_data(as_text=True)
    assert db.get_dataset(conn, ds)["n_months"] == 120


def test_shock_file_raises_alerts_for_pharmacy_and_total(fresh):
    app, conn, ds = fresh
    c = client_for(app, "fm")
    add_months(c, ds, "TH01_new_months_2025_shock.csv")
    alerts = db.list_alerts(conn, ds)
    hits = {(a["series"], a["month"][:7]) for a in alerts}
    for s in ("Pharmacy", TOTAL):
        for m in ("2025-03", "2025-04"):
            assert (s, m) in hits
            a = next(a for a in alerts if a["series"] == s and a["month"][:7] == m)
            assert a["direction"] == "below"
    page = c.get(f"/alerts?dataset={ds}&series=Pharmacy").get_data(as_text=True)
    assert "2025-03" in page and "Below range" in page
    audit_alerts = [e for e in db.list_audit(conn) if e["action"] == "alert_raised"]
    assert len(audit_alerts) == len(alerts)


def test_normal_file_alerts_are_upward_price_step(fresh):
    """Agreed finding (CHAPTER4_NOTES L1): the normal 2025 file still raises alerts because of the
    +35.6% January 2025 price step; every one of them is ABOVE the range, none below."""
    app, conn, ds = fresh
    add_months(client_for(app, "fm"), ds, "TH01_new_months_2025.csv")
    alerts = db.list_alerts(conn, ds)
    assert all(a["direction"] == "above" for a in alerts)


def test_hod_sees_only_own_department_alerts_after_append(fresh):
    app, conn, ds = fresh
    add_months(client_for(app, "fm"), ds, "TH01_new_months_2025_shock.csv")
    page = client_for(app, "hod").get(f"/alerts?dataset={ds}").get_data(as_text=True)
    assert "<tr><td>Pharmacy</td>" in page
    assert f"<tr><td>{TOTAL}</td>" not in page and "<tr><td>Laboratory</td>" not in page
