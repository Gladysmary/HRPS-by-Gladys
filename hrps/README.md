# Hospital Revenue Prediction System (HRPS)

Final-year project, Godfrey Okoye University, Enugu: *Development of a Hospital Revenue Prediction System using Machine Learning*.

A finance manager uploads monthly revenue by department. The system:
- cleans the data;
- tests five forecasting models on past data and picks the best one for each department and for the hospital total;
- makes 12-month forecasts that add up across departments, each with an 80% range;
- shows them to each user according to their role.

New months can be added later. The system then raises an alert when actual revenue falls outside the forecast range, and retrains.

It runs **fully offline** on one computer or a hospital server. No data is sent anywhere.

- How each part works, for the defence: [HOW_IT_WORKS.md](HOW_IT_WORKS.md)
- Results, deviations and limitations for Chapter 4: [CHAPTER4_NOTES.md](CHAPTER4_NOTES.md)

---

## 1. Requirements

- Windows 10/11, Linux or macOS
- Python **3.10 or later** (developed and tested with Python 3.14.0 on Windows 10)
- About 1 GB of free disk space and 4 GB of RAM
- A modern browser (Edge, Chrome or Firefox)
- Internet is needed **only once**, to install the Python packages

## 2. Installation on Windows

Open **PowerShell** in the `hrps` folder (in File Explorer: Shift + right-click on the folder, then "Open PowerShell window here").

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
#    If PowerShell refuses to run the script, run this once and try again:
#    Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

# 2. Install the packages (exact versions are pinned)
pip install -r requirements.txt

# 3. Create the first administrator (you will be asked for a password; nothing is shown as you type)
python scripts\create_admin.py

# 4. Start the system
python run.py
```

Open **http://127.0.0.1:5000** in the browser and log in as the administrator.

To stop the server, press **Ctrl + C** in PowerShell. Next time, only steps 1 (the activate line) and 4 are needed.

The first start creates the `instance/` folder, which holds:
- `hrps.db`: the database;
- `secret_key`: a random key used to sign sessions;
- `uploads/`: the uploaded files.

**Never share or commit `instance/`.**

## 3. Demo script for the defence (about 15 minutes)

Before the defence:
1. Do the installation steps above.
2. As administrator, create one user for each role (menu **Users → Add a user**). Use these usernames:
   - `femi` – Finance Manager
   - `bola` – Budget Analyst
   - `hope` – Head of Department, department `Pharmacy`
   - `chidi` – Management
3. Log in once as each of them and set their password. The system asks for this at first log-in.
4. Optional: as `femi`, do steps 2–4 below in advance, so you don't have to wait for training during the defence. Training takes 2–3 minutes per run.

The demo files are in `data/uploads/` (see [data/uploads/README.md](data/uploads/README.md)). If they are missing, run `python scripts\make_demo_uploads.py`.

| # | Log in as | Do this | What to point out |
|---|---|---|---|
| 1 | femi | **Upload data**: name "Short file", file `bad_only_24_months.csv` | Rejected with a clear message and a template download (FR4) |
| 2 | femi | **Upload data**: name "TH01 raw", file `TH01_raw_upload.csv` | Cleaning report: 4 duplicates removed, 27 values filled, 4 data-entry errors replaced; COVID/strike dips kept (FR5, FR6) |
| 3 | femi | **Upload data**: name "TH01 Teaching Hospital", file `TH01_upload_to_2024.csv`, then **Start training** | Status page updates by itself (background training, FR7) |
| 4 | femi | When it succeeds: **Dashboard** | Cards, chart with 80% range, department shares, table; switch Monthly/Quarterly/Annual (FR8, FR9) |
| 5 | femi | **Model performance** | MASE of five models per series; chosen model; comparison with the seasonal naive baseline and the reconciliation methods (FR11, NFR5) |
| 6 | femi | **Add new months**: dataset TH01, file `TH01_new_months_2025_shock.csv` (an **artificial** test file, with all departments cut by 35% in Mar–Apr 2025) | Cleaning report of the new rows, number of alerts, automatic retraining (FR15) |
| 7 | femi | **Alerts** (red count in the menu), then **Show on chart** for Pharmacy 2025-03 | The alert month is marked in red on the chart. Point out the note: an alert means *check this*, not *error* (FR16) |
| 8 | femi | Try the same file again | "Months already exist": rejected unless "replace" is ticked |
| 9 | femi | **Export CSV** and **Print view** | CSV opens in Excel; print layout (FR12) |
| 10 | hope | Dashboard and Alerts | Only Pharmacy is visible; no total, no other departments (FR10) |
| 11 | hope | Change the address to `...&series=Hospital total` | **403 Access denied** (server-side role check, NFR1) |
| 12 | chidi | Dashboard; then open `/performance` | Dashboard works; performance page gives 403 (Table 3.6) |
| 13 | admin | **Users**: edit a user, untick "active" | That user is logged out at their next click (FR2) |
| 14 | admin | **Audit log** | Log-ins, failed log-ins, uploads, training, alerts, exports, user changes, with time and IP (FR13) |
| 15 | any | Type a wrong password 5 times | Account locked for 15 minutes; the same message each time; lock-out in the audit log |

Two more datasets are worth showing:
- `Demo_Hospital_5_depts.csv`: a made-up hospital with different department names. It shows that the system is not tied to the starter data.
- `MD_H09_upload.csv` with currency **USD**: real Maryland hospital data. The dashboard shows `$`, and a note says that the Nigerian inflation and exchange-rate features were not used.

## 4. Using it on the hospital network (HTTPS is required)

By default the server listens only on `127.0.0.1`, so only the computer it runs on can reach it. To let other computers on the hospital network use it:

1. **Put it behind HTTPS. This is required.** Without HTTPS, passwords and revenue figures would travel unencrypted over the network. The usual approach is a reverse proxy with a certificate from the hospital's IT unit, for example IIS with URL Rewrite/ARR on Windows, or nginx/Caddy on Linux. The proxy forwards HTTPS traffic to `http://127.0.0.1:5000`.
2. Tell the system that HTTPS is on, so that session cookies are marked `Secure`:
   ```powershell
   $env:HRPS_HTTPS = "1"
   python run.py
   ```
   Keep `HRPS_HOST` at its default, 127.0.0.1, when a proxy on the same machine forwards the traffic. Set `$env:HRPS_HOST = "0.0.0.0"` only if the HTTPS proxy runs on another machine. In that case, restrict access with the firewall.
3. Debug mode is always off. Never run it with `flask run --debug` on a network.
4. For many simultaneous users, a production WSGI server (for example `waitress`) can replace `python run.py`. For a single finance office, `run.py` (threaded) is enough.

## 5. Backups

```powershell
python scripts\backup_db.py                 # -> instance\backups\hrps_YYYY-MM-DD_HHMMSS.db
python scripts\backup_db.py E:\hrps_backups # -> another folder, e.g. a USB drive
```

The backup is safe to take while the system is running. To restore, stop the server and copy the backup over `instance\hrps.db`. Backups contain the hospital's financial data, so store them securely.

## 6. Real hospital data

Put real files in `data/private/`. That folder is git-ignored, and none of the scripts read it. Upload the file through the web page.

The file needs the columns `date, department, revenue` and, optionally, `payer_type`, with at least 36 months. It can have any number of departments, with any names.

## 7. Tests, evaluation and screenshots

```powershell
pip install -r requirements-dev.txt          # adds bandit and pip-audit
python -m pytest -q                          # all tests (about 12 minutes; trains real models)
python scripts\make_test_results.py          # runs the tests and writes reports\test_results.csv
python scripts\run_evaluation.py             # Chapter 4 tables and figures in reports\ (10-15 minutes)
pip install playwright                       # once, for screenshots
python scripts\take_screenshots.py           # screenshots in reports\screenshots\ (uses Edge)
bandit -r app engine db                      # security scan of the code
pip-audit -r requirements.txt                # known vulnerabilities in the packages
python -m engine.pipeline data\uploads\TH01_upload.csv --currency NGN   # one training run, with timings
```

## 8. Folder structure

```
hrps/
  app/          Flask web application: auth.py (log-in, roles), scope.py (department checks),
                routes/ (pages), templates/ (HTML), static/ (CSS, JS, local Chart.js)
  engine/       Forecasting engine: cleaning.py, features.py, models.py, backtest.py,
                reconcile.py, intervals.py, pipeline.py
  db/           schema.sql (7 tables), database.py (queries), training.py (runs training)
  data/         macro/ (NBS inflation, CBN exchange rate), uploads/ (demo files), private/ (real data)
  scripts/      make_demo_uploads, create_admin, backup_db, run_evaluation, take_screenshots,
                make_test_results
  tests/        pytest tests
  reports/      evaluation tables and figures, test results, security reports, screenshots
  instance/     database, secret key, uploaded files (created on first run; never shared)
```

`scripts/make_demo_uploads.py` reads the starter data from `../starter_data/`, the folder next to `hrps/`.
