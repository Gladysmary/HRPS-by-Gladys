"""Capture screenshots of every page for each role (Chapter 4), using Playwright.

    python scripts/take_screenshots.py          # all five models (takes ~6-8 minutes)
    python scripts/take_screenshots.py --fast   # seasonal naive + Holt-Winters only (quick check)

A temporary demo instance is created (its own database, users with random passwords that
are only kept in memory), the real server is started on 127.0.0.1, and the browser goes
through the pages as each role would. Screenshots go to reports/screenshots/.
Browser console errors (e.g. Content-Security-Policy violations) are listed at the end and
saved to reports/screenshots/console_errors.txt.

Uses the installed Microsoft Edge if present, otherwise Playwright's Chromium.
"""

import argparse
import secrets
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from playwright.sync_api import sync_playwright  # noqa: E402
from werkzeug.security import generate_password_hash  # noqa: E402
from werkzeug.serving import make_server  # noqa: E402

from app import create_app  # noqa: E402
from db import database as db  # noqa: E402
from db.training import execute_run  # noqa: E402
from engine.models import HoltWinters, SeasonalNaive  # noqa: E402
from engine.pipeline import load_and_clean  # noqa: E402

HRPS = Path(__file__).resolve().parents[1]
UPLOADS = HRPS / "data" / "uploads"
OUT = HRPS / "reports" / "screenshots"
USERS = {"admin": ("ada.admin", "Ada Okafor", None), "finance_manager": ("femi.finance", "Femi Eze", None),
         "budget_analyst": ("bola.budget", "Bola Nwosu", None),
         "head_of_department": ("hope.pharmacy", "Hope Obi", "Pharmacy"),
         "management": ("chidi.cmd", "Dr Chidi Ani", None)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="train with seasonal naive + Holt-Winters only")
    args = ap.parse_args()
    kwargs = {"models": [SeasonalNaive, HoltWinters]} if args.fast else {}
    OUT.mkdir(parents=True, exist_ok=True)
    instance = Path(tempfile.mkdtemp(prefix="hrps_demo_"))
    app = create_app({"INSTANCE_PATH": str(instance), "PIPELINE_KWARGS": kwargs})
    conn = db.connect(app.config["DATABASE"])
    pw = {role: secrets.token_urlsafe(12) + "a1" for role in USERS}
    ids = {}
    for role, (username, name, dept) in USERS.items():
        ids[role] = db.create_user(conn, username, name, generate_password_hash(pw[role]), role, dept,
                                   must_change_password=False)
    new_pw = secrets.token_urlsafe(12) + "b2"
    db.create_user(conn, "new.user", "New User", generate_password_hash(new_pw), "budget_analyst")
    print("Training the starting dataset (TH01 to Dec 2024)...", flush=True)
    long, rep = load_and_clean(UPLOADS / "TH01_upload_to_2024.csv")
    ds = db.create_dataset(conn, "TH01 Teaching Hospital", "NGN", ids["finance_manager"], long, rep,
                           "TH01_upload_to_2024.csv")
    execute_run(app.config["DATABASE"], db.create_run(conn, ds, ids["finance_manager"]), **kwargs)

    server = make_server("127.0.0.1", 0, app, threaded=True)
    base = f"http://127.0.0.1:{server.server_port}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    console_errors = []

    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(channel="msedge")
        except Exception:
            browser = p.chromium.launch()
        shots = []

        def session(role=None, user=None, password=None):
            ctx = browser.new_context(viewport={"width": 1366, "height": 900})
            page = ctx.new_page()
            page.on("console", lambda m: console_errors.append(f"{page.url}: {m.text}") if m.type == "error" else None)
            if role or user:
                page.goto(base + "/login")
                page.fill("#username", user or USERS[role][0])
                page.fill("#password", password or pw[role])
                page.click("button[type=submit]")
                page.wait_for_load_state("networkidle")
            return ctx, page

        def shot(page, name, url=None, wait_chart=False):
            if url:
                page.goto(base + url)
            page.wait_for_load_state("networkidle")
            if wait_chart:
                page.wait_for_timeout(1200)            # let Chart.js finish its animation
            path = OUT / f"{name}.png"
            page.screenshot(path=str(path), full_page=True)
            shots.append(name)
            print("  saved", path.name, flush=True)

        # logged out
        ctx, page = session()
        shot(page, "01_login", "/login")
        page.fill("#username", "femi.finance")
        page.fill("#password", "wrong-password1")
        page.click("button[type=submit]")
        shot(page, "02_login_failed")
        ctx.close()

        # first log-in of a new user: must change password
        ctx, page = session(user="new.user", password=new_pw)
        shot(page, "03_first_login_change_password")
        ctx.close()

        # finance manager
        ctx, page = session("finance_manager")
        shot(page, "10_fm_upload_form", "/upload")
        page.fill("#name", "Short file test")
        page.set_input_files("#file", str(UPLOADS / "bad_only_24_months.csv"))
        page.click("form[enctype] button[type=submit]")
        shot(page, "11_fm_upload_rejected_24_months")
        page.goto(base + "/upload")
        page.fill("#name", "TH01 raw (cleaning demo)")
        page.set_input_files("#file", str(UPLOADS / "TH01_raw_upload.csv"))
        page.click("form[enctype] button[type=submit]")
        shot(page, "12_fm_upload_cleaning_report")
        page.goto(base + "/upload")
        page.fill("#name", "Demo Hospital (5 departments)")
        page.set_input_files("#file", str(UPLOADS / "Demo_Hospital_5_depts.csv"))
        page.click("form[enctype] button[type=submit]")
        page.wait_for_load_state("networkidle")
        page.click("button:has-text('Start training')")
        page.wait_for_timeout(800)
        shot(page, "13_fm_training_status_running")
        page.wait_for_selector("#status-link:not(.hidden)", timeout=900_000)
        shot(page, "14_fm_training_status_succeeded")
        shot(page, "15_fm_new_months_form", "/new-months")
        page.select_option("#dataset_id", str(ds))
        page.set_input_files("#file", str(UPLOADS / "TH01_new_months_2025_shock.csv"))
        page.click("form[enctype] button[type=submit]")
        shot(page, "16_fm_new_months_result_alerts")
        page.click("a.button:has-text('See training status')")
        page.wait_for_selector("#status-link:not(.hidden)", timeout=900_000)
        shot(page, "17_fm_retraining_succeeded")
        shot(page, "18_fm_dashboard_monthly_total", f"/dashboard?dataset={ds}&period=M", wait_chart=True)
        shot(page, "19_fm_dashboard_quarterly_total", f"/dashboard?dataset={ds}&period=Q", wait_chart=True)
        shot(page, "20_fm_dashboard_annual_total", f"/dashboard?dataset={ds}&period=A", wait_chart=True)
        shot(page, "21_fm_alerts", f"/alerts?dataset={ds}")
        shot(page, "22_fm_dashboard_pharmacy_alert_marked",
             f"/dashboard?dataset={ds}&series=Pharmacy&period=M&highlight=2025-03", wait_chart=True)
        shot(page, "23_fm_model_performance", f"/performance?dataset={ds}")
        shot(page, "24_fm_print_view", f"/print?dataset={ds}&period=Q")
        shot(page, "25_fm_datasets", "/datasets")
        shot(page, "26_fm_train_page", "/train")
        demo = conn.execute("SELECT id FROM datasets WHERE name LIKE 'Demo%'").fetchone()[0]
        shot(page, "27_fm_dashboard_demo_5_departments", f"/dashboard?dataset={demo}", wait_chart=True)
        ctx.close()

        # budget analyst
        ctx, page = session("budget_analyst")
        shot(page, "30_ba_dashboard", f"/dashboard?dataset={ds}&series=Laboratory", wait_chart=True)
        shot(page, "31_ba_model_performance", f"/performance?dataset={ds}")
        ctx.close()

        # head of department (Pharmacy)
        ctx, page = session("head_of_department")
        shot(page, "40_hod_dashboard_own_department", f"/dashboard?dataset={ds}", wait_chart=True)
        shot(page, "41_hod_alerts_own_department", f"/alerts?dataset={ds}")
        shot(page, "42_hod_403_total_by_url", f"/dashboard?dataset={ds}&series=Hospital%20total")
        shot(page, "43_hod_403_other_department_export", f"/export.csv?dataset={ds}&series=Laboratory")
        ctx.close()

        # management
        ctx, page = session("management")
        shot(page, "50_mgmt_dashboard", f"/dashboard?dataset={ds}&period=Q", wait_chart=True)
        shot(page, "51_mgmt_403_model_performance", f"/performance?dataset={ds}")
        ctx.close()

        # administrator
        ctx, page = session("admin")
        shot(page, "60_admin_users", "/admin/users")
        shot(page, "61_admin_new_user_form", "/admin/users/new")
        shot(page, "62_admin_edit_hod", f"/admin/users/{ids['head_of_department']}")
        shot(page, "63_admin_audit_log", "/admin/audit")
        shot(page, "64_admin_403_dashboard", "/dashboard")
        ctx.close()
        browser.close()

    server.shutdown()
    (OUT / "console_errors.txt").write_text("\n".join(console_errors) or "No browser console errors.\n",
                                           encoding="utf8")
    print(f"{len(shots)} screenshots in {OUT}")
    print("Browser console errors:", len(console_errors))
    for e in console_errors:
        print("  ", e)


if __name__ == "__main__":
    main()
