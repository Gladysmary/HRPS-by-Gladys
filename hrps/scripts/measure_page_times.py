"""Measure page load times in a real browser (NFR2: dashboard pages within 3 seconds).

    python scripts/measure_page_times.py

Creates a temporary instance with TH01 (Jan 2016 - Dec 2024, trained) plus the 2025 shock months
(alerts, retrained), starts the real server on 127.0.0.1 and opens each page 5 times in
Microsoft Edge (Playwright). The time is from the start of navigation until the network is
idle, so it includes the chart-data request and drawing the chart.
Training uses the fast model set; the size of the stored forecasts (108 rows) is the same
as with all five models, so page times are not affected.
Writes reports/page_load_times.csv.
"""

import csv
import secrets
import statistics
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
from playwright.sync_api import sync_playwright  # noqa: E402
from werkzeug.security import generate_password_hash  # noqa: E402
from werkzeug.serving import make_server  # noqa: E402

from app import create_app  # noqa: E402
from db import database as db  # noqa: E402
from db.training import add_new_months, execute_run  # noqa: E402
from engine.models import HoltWinters, SeasonalNaive  # noqa: E402
from engine.pipeline import load_and_clean  # noqa: E402

HRPS = Path(__file__).resolve().parents[1]
UPLOADS = HRPS / "data" / "uploads"
REPEATS = 5


def main():
    fast = {"models": [SeasonalNaive, HoltWinters]}
    app = create_app({"INSTANCE_PATH": tempfile.mkdtemp(prefix="hrps_timing_"), "PIPELINE_KWARGS": fast})
    conn = db.connect(app.config["DATABASE"])
    pw = secrets.token_urlsafe(12) + "a1"
    fm = db.create_user(conn, "fm", "Finance", generate_password_hash(pw), "finance_manager", must_change_password=False)
    db.create_user(conn, "hod", "Head", generate_password_hash(pw), "head_of_department", "Pharmacy",
                   must_change_password=False)
    long, rep = load_and_clean(UPLOADS / "TH01_upload_to_2024.csv")
    ds = db.create_dataset(conn, "TH01", "NGN", fm, long, rep)
    execute_run(app.config["DATABASE"], db.create_run(conn, ds, fm), **fast)
    run2, _, _ = add_new_months(conn, ds, fm, pd.read_csv(UPLOADS / "TH01_new_months_2025_shock.csv"))
    execute_run(app.config["DATABASE"], run2, **fast)

    server = make_server("127.0.0.1", 0, app, threaded=True)
    base = f"http://127.0.0.1:{server.server_port}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    pages = [("fm", "Dashboard monthly (total)", f"/dashboard?dataset={ds}&period=M"),
             ("fm", "Dashboard quarterly (total)", f"/dashboard?dataset={ds}&period=Q"),
             ("fm", "Dashboard annual (total)", f"/dashboard?dataset={ds}&period=A"),
             ("fm", "Dashboard monthly (Pharmacy)", f"/dashboard?dataset={ds}&series=Pharmacy&period=M"),
             ("fm", "Alerts", f"/alerts?dataset={ds}"),
             ("fm", "Model performance", f"/performance?dataset={ds}"),
             ("fm", "Print view (quarterly)", f"/print?dataset={ds}&period=Q"),
             ("hod", "Dashboard (Head of Department)", f"/dashboard?dataset={ds}")]
    rows = []
    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(channel="msedge")
        except Exception:
            browser = p.chromium.launch()
        pages_by_user = {}
        for user in ("fm", "hod"):
            ctx = browser.new_context()
            page = ctx.new_page()
            page.goto(base + "/login")
            page.fill("#username", user)
            page.fill("#password", pw)
            page.click("button[type=submit]")
            page.wait_for_load_state("networkidle")
            pages_by_user[user] = page
        for user, name, url in pages:
            page = pages_by_user[user]
            page.goto(base + url)                          # warm-up (not counted)
            page.wait_for_load_state("networkidle")
            times = []
            for _ in range(REPEATS):
                t0 = time.perf_counter()
                page.goto(base + url)
                page.wait_for_load_state("networkidle")
                times.append(time.perf_counter() - t0)
            rows.append({"page": name, "url": url.split("?")[0], "repeats": REPEATS,
                         "median_s": round(statistics.median(times), 3), "max_s": round(max(times), 3),
                         "within_3s": max(times) < 3.0})
            print(f"{name:34s} median {statistics.median(times):.3f} s, max {max(times):.3f} s", flush=True)
        browser.close()
    server.shutdown()
    out = HRPS / "reports" / "page_load_times.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("Written", out)


if __name__ == "__main__":
    main()
