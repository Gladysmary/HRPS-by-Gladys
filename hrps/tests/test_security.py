"""Security tests (the build prompt's "Security requirements")."""

import io
import re
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest
from werkzeug.security import generate_password_hash

from db import database as db
from tests.conftest import FAST, PASSWORD, UPLOADS, client_for, csrf_from, login, make_app, token

FM = "finance_manager"


@pytest.fixture
def app_users(tmp_path):
    app = make_app(tmp_path)
    conn = db.connect(app.config["DATABASE"])
    ids = {
        "admin": db.create_user(conn, "admin1", "Admin", generate_password_hash(PASSWORD), "admin",
                                must_change_password=False),
        "fm": db.create_user(conn, "fm", "Fin", generate_password_hash(PASSWORD), FM, must_change_password=False),
        "new": db.create_user(conn, "newbie", "New", generate_password_hash(PASSWORD), "budget_analyst"),
    }
    return app, conn, ids


# ---------------------------------------------------------------- authentication

def test_no_plain_text_passwords_in_database(app_users):
    app, conn, ids = app_users
    c = client_for(app, "admin")
    c.post("/admin/users/new", data={"csrf_token": token(c), "full_name": "X", "username": "xuser",
                                     "role": "management", "password": "Another9pass"})
    dump = "\n".join(conn.iterdump())
    assert PASSWORD not in dump and "Another9pass" not in dump
    for (h,) in conn.execute("SELECT password_hash FROM users"):
        assert h.startswith(("scrypt:", "pbkdf2:"))


def test_same_error_for_unknown_user_and_wrong_password(app_users):
    app, conn, ids = app_users
    a = login(app.test_client(), "nobody", "whatever1")
    b = login(app.test_client(), "fm", "wrongpass1")
    assert a.status_code == b.status_code == 401
    msg = lambda r: re.search(r'class="flash error">([^<]+)<', r.get_data(as_text=True)).group(1)
    assert msg(a) == msg(b) == "Incorrect username or password."


def test_lockout_after_five_failures(app_users):
    app, conn, ids = app_users
    for _ in range(5):
        assert login(app.test_client(), "fm", "wrongpass1").status_code == 401
    r = login(app.test_client(), "fm", PASSWORD)                  # right password, but locked
    assert r.status_code == 401 and "Incorrect username or password." in r.get_data(as_text=True)
    actions = [e["action"] for e in db.list_audit(conn)]
    assert actions.count("login_failed") == 6 and "account_locked" in actions
    # after 15 minutes the account opens again
    past = (datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat()
    conn.execute("UPDATE users SET locked_until = ? WHERE id = ?", (past, ids["fm"]))
    conn.commit()
    assert login(app.test_client(), "fm", PASSWORD).status_code == 302


def test_failed_and_successful_logins_are_audited_with_ip(app_users):
    app, conn, ids = app_users
    login(app.test_client(), "fm", "wrongpass1")
    login(app.test_client(), "fm", PASSWORD)
    entries = db.list_audit(conn)
    assert {e["action"] for e in entries} >= {"login_failed", "login_success"}
    assert all(e["ip"] == "127.0.0.1" and e["time"] for e in entries)


def test_sql_injection_in_login(app_users):
    app, conn, ids = app_users
    for attack in ["' OR '1'='1", "admin' --", "admin'; DROP TABLE users; --", "\" OR \"\"=\""]:
        r = login(app.test_client(), attack, attack)
        assert r.status_code == 401
    assert conn.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 3     # table still there


def test_sql_injection_in_forms_is_stored_as_text(app_users):
    app, conn, ids = app_users
    c = client_for(app, "fm")
    name = "x'); DROP TABLE datasets; --"
    r = c.post("/upload", data={"csrf_token": token(c), "name": name, "currency": "NGN",
                                "file": (io.BytesIO((UPLOADS / "Demo_Hospital_5_depts.csv").read_bytes()), "d.csv")},
               content_type="multipart/form-data")
    assert r.status_code == 302
    assert conn.execute("SELECT name FROM datasets").fetchone()[0] == name
    assert c.get("/dashboard?dataset=1%20OR%201=1").status_code == 404


def test_password_policy_and_first_login_change(app_users):
    app, conn, ids = app_users
    c = app.test_client()
    r = login(c, "newbie")
    assert r.status_code == 302
    r = c.get("/dashboard")
    assert r.status_code == 302 and "/account/password" in r.headers["Location"]   # must change first
    for bad in ["short1", "lettersonly", "12345678"]:
        r = c.post("/account/password", data={"csrf_token": token(c), "current_password": PASSWORD,
                                              "new_password": bad, "confirm_password": bad})
        assert r.status_code == 400
    r = c.post("/account/password", data={"csrf_token": token(c), "current_password": PASSWORD,
                                          "new_password": "Better123", "confirm_password": "Better123"})
    assert r.status_code == 302
    assert c.get("/dashboard").status_code == 200
    assert "password_changed" in [e["action"] for e in db.list_audit(conn)]


def test_session_cookie_flags_and_regeneration(app_users):
    app, conn, ids = app_users
    c = app.test_client()
    c.get("/login")
    before = c.get_cookie("hrps_session")
    r = login(c, "fm")
    cookie = r.headers["Set-Cookie"]
    assert "HttpOnly" in cookie and "SameSite=Lax" in cookie
    assert before is None or c.get_cookie("hrps_session").value != before.value
    https_app = make_app(app.instance_path, SESSION_COOKIE_SECURE=True)
    r = login(https_app.test_client(), "fm")
    assert "Secure" in r.headers["Set-Cookie"]


def test_session_times_out_after_30_minutes(app_users):
    app, conn, ids = app_users
    c = client_for(app, "fm")
    assert c.get("/upload").status_code == 200
    with c.session_transaction() as s:
        s["last_seen"] = (datetime.now(timezone.utc) - timedelta(minutes=31)).timestamp()
    r = c.get("/upload")
    assert r.status_code == 302 and "/login" in r.headers["Location"]
    assert c.get("/upload").status_code == 302                    # stays logged out


def test_logout_clears_session_and_old_cookie_is_useless(app_users):
    app, conn, ids = app_users
    c = client_for(app, "fm")
    with c.session_transaction() as s:
        stolen = dict(s)
    r = c.post("/logout", data={"csrf_token": token(c)})
    assert r.status_code == 302
    thief = app.test_client()
    with thief.session_transaction() as s:
        s.update(stolen)                                          # replay the old cookie contents
    assert thief.get("/upload").status_code == 302


@pytest.mark.parametrize("role", ["admin", "finance_manager", "budget_analyst", "head_of_department", "management"])
def test_every_role_can_log_out(seeded, role):
    c = client_for(seeded["app"], role)
    assert c.post("/logout", data={"csrf_token": token(c)}).status_code == 302
    assert c.get("/account/password").status_code == 302


def test_deactivated_user_logged_out_at_next_request(app_users):
    app, conn, ids = app_users
    user = client_for(app, "fm")
    assert user.get("/upload").status_code == 200
    admin = client_for(app, "admin")
    r = admin.post(f"/admin/users/{ids['fm']}", data={"csrf_token": token(admin), "full_name": "Fin",
                                                       "role": FM, "department": ""})       # is_active unticked
    assert r.status_code == 302
    r = user.get("/upload")
    assert r.status_code == 302 and "/login" in r.headers["Location"]
    assert login(app.test_client(), "fm").status_code == 401


def test_last_active_admin_cannot_be_deactivated_or_demoted(app_users):
    app, conn, ids = app_users
    c = client_for(app, "admin")
    for data in [{"role": "admin"}, {"role": "management", "is_active": "on"}]:
        r = c.post(f"/admin/users/{ids['admin']}", data={"csrf_token": token(c), "full_name": "Admin", **data})
        assert r.status_code == 400 and "last active administrator" in r.get_data(as_text=True)
    assert db.get_user(conn, ids["admin"])["is_active"] == 1


def test_only_admin_creates_users_and_changes_roles(seeded):
    for role in ["finance_manager", "budget_analyst", "head_of_department", "management"]:
        c = client_for(seeded["app"], role)
        r = c.post("/admin/users/new", data={"csrf_token": token(c), "full_name": "Evil", "username": "evil",
                                             "role": "admin", "password": "Evil12345"})
        assert r.status_code == 403
    conn = db.connect(seeded["app"].config["DATABASE"])
    assert db.get_user_by_username(conn, "evil") is None


def test_user_changes_are_audited(app_users):
    app, conn, ids = app_users
    c = client_for(app, "admin")
    c.post("/admin/users/new", data={"csrf_token": token(c), "full_name": "Head", "username": "head1",
                                     "role": "head_of_department", "department": "Pharmacy", "password": "Head12345"})
    uid = db.get_user_by_username(conn, "head1")["id"]
    c.post(f"/admin/users/{uid}", data={"csrf_token": token(c), "full_name": "Head", "role": "management",
                                        "is_active": "on"})
    details = [e["details"] for e in db.list_audit(conn) if e["action"] in ("user_created", "user_updated")]
    assert any("head1" in d and "head_of_department" in d for d in details)
    assert any("role head_of_department -> management" in d for d in details)


def test_secret_key_is_random_and_stored_in_instance(tmp_path):
    a = make_app(tmp_path / "a")
    b = make_app(tmp_path / "b")
    assert a.config["SECRET_KEY"] != b.config["SECRET_KEY"] and len(a.config["SECRET_KEY"]) == 64
    assert (tmp_path / "a" / "secret_key").read_text().strip() == a.config["SECRET_KEY"]
    assert make_app(tmp_path / "a").config["SECRET_KEY"] == a.config["SECRET_KEY"]      # kept across restarts
    gitignore = (UPLOADS.parents[1] / ".gitignore").read_text()
    for entry in ["instance/", "data/private/", "*.db", "secret_key"]:
        assert entry in gitignore


# ---------------------------------------------------------------- CSRF

def test_csrf_missing_is_rejected(app_users):
    app, conn, ids = app_users
    r = app.test_client().post("/login", data={"username": "fm", "password": PASSWORD})
    assert r.status_code == 400 and "security token" in r.get_data(as_text=True)
    c = client_for(app, "admin")
    r = c.post("/admin/users/new", data={"full_name": "X", "username": "nocsrf", "role": "management",
                                         "password": "Valid1234"})
    assert r.status_code == 400 and db.get_user_by_username(conn, "nocsrf") is None
    r = c.post("/admin/users/new", data={"csrf_token": "forged-token", "full_name": "X", "username": "nocsrf",
                                         "role": "management", "password": "Valid1234"})
    assert r.status_code == 400 and db.get_user_by_username(conn, "nocsrf") is None


def test_every_form_has_a_csrf_token(seeded):
    c = client_for(seeded["app"], "finance_manager")
    for url in ["/upload", "/new-months", "/train", "/account/password", f"/datasets/{seeded['th01']}"]:
        html = c.get(url).get_data(as_text=True)
        posts = re.findall(r'<form method="post".*?</form>', html, flags=re.S)
        assert posts and all('name="csrf_token"' in f for f in posts), url


# ---------------------------------------------------------------- XSS

def test_xss_in_dataset_and_department_names_is_escaped(app_users):
    app, conn, ids = app_users
    df = pd.read_csv(UPLOADS / "Demo_Hospital_5_depts.csv")
    df.loc[df["department"] == "Dental", "department"] = '<img src=x onerror="alert(1)">'
    c = client_for(app, "fm")
    name = "<script>alert('xss')</script>"
    r = c.post("/upload", data={"csrf_token": token(c), "name": name, "currency": "NGN",
                                "file": (io.BytesIO(df.to_csv(index=False).encode()), "x.csv")},
               content_type="multipart/form-data")
    assert r.status_code == 302
    ds = conn.execute("SELECT id FROM datasets").fetchone()[0]
    c.post("/train", data={"csrf_token": token(c), "dataset_id": ds})
    for url in ["/datasets", f"/datasets/{ds}", f"/dashboard?dataset={ds}",
                f"/performance?dataset={ds}", "/train", f"/print?dataset={ds}"]:
        html = c.get(url).get_data(as_text=True)
        assert "<script>alert" not in html and '<img src=x onerror' not in html, url
    assert "&lt;script&gt;" in c.get("/datasets").get_data(as_text=True)
    assert "&lt;img src=x onerror=" in c.get(f"/datasets/{ds}").get_data(as_text=True)
    api = c.get(f"/api/chart?dataset={ds}&series=Hospital%20total").get_data(as_text=True)
    assert "<img" not in api                                       # JSON escapes < as \u003c
    admin = client_for(app, "admin")
    audit = admin.get("/admin/audit").get_data(as_text=True)
    assert "<script>alert" not in audit


# ---------------------------------------------------------------- uploads

def test_oversized_upload_rejected(app_users):
    app, conn, ids = app_users
    c = client_for(app, "fm")
    big = b"date,department,revenue\n" + b"2020-01-01,Pharmacy,1000\n" * 450_000     # ~11 MB
    r = c.post("/upload", data={"csrf_token": token(c), "name": "big", "currency": "NGN",
                                "file": (io.BytesIO(big), "big.csv")}, content_type="multipart/form-data")
    assert r.status_code == 413 and "larger than 10 MB" in r.get_data(as_text=True)


@pytest.mark.parametrize("filename", ["data.xlsx", "evil.py", "noextension", "x.csv.exe"])
def test_non_csv_upload_rejected(app_users, filename):
    app, conn, ids = app_users
    c = client_for(app, "fm")
    r = c.post("/upload", data={"csrf_token": token(c), "name": "x", "currency": "NGN",
                                "file": (io.BytesIO(b"date,department,revenue\n"), filename)},
               content_type="multipart/form-data")
    assert r.status_code == 400 and "Only .csv files" in r.get_data(as_text=True)


def test_path_traversal_filename_is_sanitised(app_users):
    app, conn, ids = app_users
    c = client_for(app, "fm")
    r = c.post("/upload", data={"csrf_token": token(c), "name": "t", "currency": "NGN",
                                "file": (io.BytesIO((UPLOADS / "Demo_Hospital_5_depts.csv").read_bytes()),
                                         "../../../app/static/evil.csv")}, content_type="multipart/form-data")
    assert r.status_code == 302
    row = conn.execute("SELECT original_filename, stored_file FROM datasets").fetchone()
    assert "/" not in row["original_filename"] and ".." not in row["original_filename"]
    assert re.fullmatch(r"[0-9a-f]{32}\.csv", row["stored_file"])
    assert not (UPLOADS.parents[1] / "app" / "static" / "evil.csv").exists()


def test_too_many_columns_rejected(app_users):
    app, conn, ids = app_users
    df = pd.read_csv(UPLOADS / "Demo_Hospital_5_depts.csv")
    for i in range(40):
        df[f"c{i}"] = 1
    c = client_for(app, "fm")
    r = c.post("/upload", data={"csrf_token": token(c), "name": "wide", "currency": "NGN",
                                "file": (io.BytesIO(df.to_csv(index=False).encode()), "w.csv")},
               content_type="multipart/form-data")
    assert r.status_code == 400 and "columns" in r.get_data(as_text=True)


# ---------------------------------------------------------------- exports

def test_formula_injection_is_neutralised_in_export(app_users):
    app, conn, ids = app_users
    df = pd.read_csv(UPLOADS / "Demo_Hospital_5_depts.csv")
    df = df.replace({"Dental": "=HYPERLINK(\"http://evil\")", "Eye Clinic": "@SUM(A1)",
                     "Physiotherapy": "+cmd|' /C calc'!A0", "Laboratory": "-2+3"})
    c = client_for(app, "fm")
    c.post("/upload", data={"csrf_token": token(c), "name": "=1+1", "currency": "NGN",
                            "file": (io.BytesIO(df.to_csv(index=False).encode()), "f.csv")},
           content_type="multipart/form-data")
    ds = conn.execute("SELECT id FROM datasets").fetchone()[0]
    c.post("/train", data={"csrf_token": token(c), "dataset_id": ds})
    text = c.get(f"/export.csv?dataset={ds}&period=A").get_data(as_text=True)
    out = pd.read_csv(io.StringIO(text))
    for value in list(out["series"].unique()) + list(out["dataset"].unique()):
        assert value[0] not in "=+-@", value
    assert "'=HYPERLINK" in text and "'@SUM" in text and "'+cmd" in text and "'-2+3" in text and "'=1+1" in text
    assert "export" in [e["action"] for e in db.list_audit(conn)]


# ---------------------------------------------------------------- HTTP

HEADERS = {"Content-Security-Policy": "script-src 'self'", "X-Content-Type-Options": "nosniff",
           "X-Frame-Options": "DENY", "Referrer-Policy": "same-origin"}


@pytest.mark.parametrize("url", ["/login", "/dashboard", "/api/chart?dataset=1", "/nope", "/admin/users"])
def test_security_headers_present(seeded, url):
    c = client_for(seeded["app"], "finance_manager")
    r = c.get(url)
    for h, v in HEADERS.items():
        assert v in r.headers.get(h, ""), (url, h)
    assert r.headers.get("Cache-Control") == "no-store"


def test_csp_has_no_unsafe_inline_and_templates_have_no_inline_script(seeded):
    csp = seeded["app"].test_client().get("/login").headers["Content-Security-Policy"]
    assert "unsafe-inline" not in csp and "unsafe-eval" not in csp
    templates = (UPLOADS.parents[1] / "app" / "templates").glob("*.html")
    for t in templates:
        html = t.read_text(encoding="utf8")
        assert not re.search(r"<script(?![^>]*\ssrc=)[^>]*>", html), t.name     # every <script> has src=
        assert " onclick=" not in html and " onload=" not in html and " style=" not in html, t.name
        assert "|safe" not in html, t.name


def test_no_external_resources(seeded):
    """Works offline: no CDN links in templates or JS (Chart.js is served locally)."""
    root = UPLOADS.parents[1] / "app"
    for f in list((root / "templates").glob("*.html")) + [root / "static/js/dashboard.js"]:
        text = f.read_text(encoding="utf8")
        assert "http://" not in text and "https://" not in text, f.name
    assert (root / "static/js/chart.umd.min.js").stat().st_size > 100_000


def test_error_pages_show_no_stack_trace(tmp_path):
    app = make_app(tmp_path)
    from app.auth import requires

    @requires("account")
    def boom():
        raise RuntimeError("secret internal detail at C:\\path\\file.py")
    app.add_url_rule("/boom", "boom", boom)
    conn = db.connect(app.config["DATABASE"])
    db.create_user(conn, "u", "U", generate_password_hash(PASSWORD), "management", must_change_password=False)
    c = client_for(app, "u")
    r = c.get("/boom")
    body = r.get_data(as_text=True)
    assert r.status_code == 500 and "Something went wrong" in body
    assert "Traceback" not in body and "secret internal detail" not in body and ".py" not in body
    r = c.get("/does-not-exist")
    assert r.status_code == 404 and "Traceback" not in r.get_data(as_text=True)
    assert app.debug is False


def test_server_binds_to_localhost_by_default():
    run_py = (UPLOADS.parents[1] / "run.py").read_text()
    assert 'os.environ.get("HRPS_HOST", "127.0.0.1")' in run_py and "debug=False" in run_py


def test_audit_log_has_no_edit_or_delete_route(seeded):
    rules = [(r.rule, r.methods) for r in seeded["app"].url_map.iter_rules() if "audit" in r.rule]
    assert rules == [("/admin/audit", {"GET", "HEAD", "OPTIONS"})]


def test_backup_script(tmp_path, monkeypatch):
    import scripts.backup_db as b
    monkeypatch.setattr(b, "HRPS", tmp_path)
    (tmp_path / "instance").mkdir()
    conn = db.connect(tmp_path / "instance" / "hrps.db")
    db.init_db(conn)
    db.audit(conn, "test")
    conn.close()
    target = b.backup(tmp_path / "bk")
    assert re.fullmatch(r"hrps_\d{4}-\d{2}-\d{2}_\d{6}\.db", target.name)
    assert db.list_audit(db.connect(target))[0]["action"] == "test"
