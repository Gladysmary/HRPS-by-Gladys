# Build prompt: Hospital Revenue Prediction System (final-year project)

Paste everything below the line into Claude Code, run from inside this folder.

---

You are building the software for my final-year Computer Science project at Godfrey Okoye University, Enugu: **"Development of a Hospital Revenue Prediction System using Machine Learning"** (Nigeria). Chapters 1–3 of my report are already written and approved in design. The system you build must match that design, because I will defend it. The report is in `docs/Hospital_Revenue_Prediction_Chapters_1-3.docx` — read Chapter 3 (and sections 2.2.5–2.2.9 of Chapter 2) before you write any code. Where this prompt and the report disagree, stop and ask me.

## Ground rules

1. **No silent design changes.** If something in the design does not work or must change, make the smallest sensible change and record it in `CHAPTER4_NOTES.md` under "Deviations from the design" (what changed, why, evidence). I must report these in Chapter 4.
2. **Never invent results.** Every number in notes, tables or figures must come from code you actually ran. If a run fails, say so.
3. **Keep it defensible.** This is a final-year project, not a product. Prefer clear, commented, simple code over clever code. I must be able to explain every module.
4. **Security comes first.** Follow the "Security requirements" section in every phase, not just at the end.
5. **Work in phases** (below). At the end of each phase, run the tests, give me a short summary, and wait for me to say "continue".
6. **Privacy.** Never open, read or print anything inside `data/private/`. That folder is for real hospital data, which I will run through the system myself. The system must work fully offline (no CDNs, no external API calls) — vendor Chart.js locally.
7. Ask me if anything is unclear. Don't assume.

## Tech stack (fixed by the report, Table 3.9)

Python 3.10+, pandas, NumPy, statsmodels, scikit-learn, XGBoost, Flask, SQLite (plain `sqlite3` or Flask-SQLAlchemy — your choice, state it), HTML/CSS/JavaScript, Chart.js (local copy). Use werkzeug for password hashing and Flask-WTF (or equivalent) for CSRF. pytest for tests. Pin versions in `requirements.txt`.

## Starter files provided (in `starter_data/` and `reference_scripts/`)

- `starter_data/department_monthly.csv`: synthetic Nigerian data, 3 hospitals (TH01 teaching, FMC01 federal medical centre, PVT01 private) × 8 departments, Jan 2016–Dec 2025, in Naira.
- `starter_data/hospital_revenue_clean.csv` and `hospital_revenue_raw.csv`: the same data at department × payer level. The **raw** copy has planted problems: about 1% missing values, 15 duplicate rows and 6 data-entry outliers.
- `starter_data/maryland_H09_upload.csv`: real hospital data (Maryland, USA, hospital "MD-H09"), Jul 2016–Jun 2026, in US dollars, 8 departments + "Other Services".
- `starter_data/nigeria_inflation_monthly.csv` (NBS year-on-year inflation, Jan 2016–Dec 2025) and `nigeria_fx_monthly.csv` (CBN ₦/US$ monthly average, Jan 2016–Dec 2025). These are already cleaned. Don't re-clean them.
- `reference_scripts/`: the scripts that generated/cleaned the above. They are for reference and documentation only. Don't rewrite or rerun them unless I ask.

Department names in the starter data: Emergency (A&E), Inpatient/Wards, Laboratory, Maternity/O&G, Outpatient/Consult, Pharmacy, Radiology/Imaging, Surgery/Theatre (+ Other Services for Maryland).

**Never hard-code department names, hospital names or the number of departments.** The system must accept *any* dataset in the template format. That means any hospital, any set of departments read from the file, NGN or USD, and any start date, as long as there are at least 36 months. This is how a real hospital's data will be uploaded later. Add a test that uploads a made-up hospital with 5 differently named departments and checks that the system trains and the dashboard works.

## Suggested structure

```
hrps/
  app/            Flask app: __init__.py, auth.py, routes/, templates/, static/ (css, js, chart.umd.min.js)
  engine/         cleaning.py, features.py, models.py, backtest.py, reconcile.py, intervals.py, pipeline.py
  db/             schema.sql, database.py
  data/           macro/ (inflation + fx), uploads/ (demo upload files), private/ (never read)
  scripts/        make_demo_uploads.py, run_evaluation.py, create_admin.py, take_screenshots.py
  tests/
  reports/        evaluation tables (CSV) and figures (PNG) for Chapter 4
  README.md, CHAPTER4_NOTES.md, requirements.txt
```

## Phase 1: Demo upload files

Write `scripts/make_demo_uploads.py`. It creates upload files in the template format (Table 3.7: `date, department, revenue, payer_type` optional) in `data/uploads/`:
- `TH01_upload.csv`, `FMC01_upload.csv`, `PVT01_upload.csv` from the clean data (with payer_type).
- `TH01_raw_upload.csv` from the raw data (this tests the cleaning module).
- `TH01_upload_to_2024.csv` (Jan 2016–Dec 2024) and `TH01_new_months_2025.csv` (Jan–Dec 2025, same format) for demonstrating FR15/FR16. Also make `TH01_new_months_2025_shock.csv`, a copy where Pharmacy and the total are cut by 35% in Mar–Apr 2025, so that alerts definitely fire in the demo. Label this file clearly as an artificial test scenario.
- `Demo_Hospital_5_depts.csv`: a made-up hospital with 5 differently named departments (e.g. Dental, Physiotherapy, Eye Clinic, Laboratory, Pharmacy), 48 months, in Naira. It exists only to prove the system is not tied to the starter data.
- `MD_H09_upload.csv` from the Maryland file.
- Bad files for testing validation: missing column, invalid dates, non-numeric revenue, only 24 months.

## Phase 2: Forecasting engine (`engine/`), with no web code

Implement exactly section 3.3.3 of the report, including step 9 (monitoring of new data).

**Validation (FR4).** The required columns are date, department and revenue. Column-name aliases are allowed (e.g. `revenue_ngn`, `amount`, `month`, `dept`). Dates must parse; revenue must be numeric; at least 36 months are required. Return clear error messages.

**Cleaning (FR5).** Steps, in order:
1. Remove exact duplicate rows.
2. Aggregate to month × department (summing payer types).
3. Insert missing months.
4. Fill gaps by linear interpolation on log revenue.
5. Detect outliers. A value is a data-entry error **only if** its robust z-score (median/MAD of the log deviation from a centred rolling median) is greater than 4 **and** it is more than 2.5 times above or below that local median. Values of 0 or less are also errors.
6. Replace each error with the local median.

The module produces a cleaning report: counts of each action plus a list of the changed cells.

The acceptance test: on `TH01_raw_upload.csv` it must find all 6 planted outliers with no false positives. Genuine shocks must survive: COVID Apr–May 2020, the strike Aug–Oct 2021, and the 2023 shock.

**Hierarchy.** The series are each department plus the hospital total.

**Models (common `fit/predict` interface, per the class diagram):**
- Seasonal naive (the baseline).
- Holt-Winters: damped additive trend and additive seasonality (period 12) on log revenue.
- SARIMA(p,1,q)(0,1,1)₁₂ on log revenue, with (p,q) chosen by AIC from (0,1), (1,1) and (1,0).
- Random Forest (300 trees) and XGBoost (400 rounds, max depth 4, learning rate 0.04). Both are **global** models trained on all series together using the **direct strategy**: one row per (series, origin t, horizon h = 1..12).
  - Target: log(y[t+h]) − log(y[t]).
  - Features:
    - Lag changes over 1, 2, 3 and 12 months.
    - Seasonal feature: log of the same target month a year earlier, relative to log y[t].
    - Rolling 3- and 12-month means, relative to y[t].
    - The target calendar month, plus its sin/cos.
    - h.
    - A series ID.
    - Inflation at origin and the 12-month log change in the exchange rate at origin.
  - Use exogenous values **at the origin only**, never future values. This avoids leakage.
  - If the dataset currency is not NGN (e.g. Maryland), drop the Nigerian macro features and record this.
  - If an upload extends past the end of the macro files, carry the last value forward, show a warning, and record it.
  - Use fixed random seeds.

**Backtesting and selection (FR7).** Use 3 rolling origins, each followed by 12 test months. The last origin ends at the last data month. Compute MAE, RMSE, MAPE and MASE for each model × series. MASE is scaled by the in-sample seasonal-naive (lag-12) MAE. For each series, select the model with the lowest MASE. Report whether it beats the seasonal naive baseline (NFR5).

**Final forecasts (FR8).**
1. Refit the selected models on all the data and forecast 12 months ahead.
2. Reconcile with **WLS structural scaling**: ỹ = S(SᵀW⁻¹S)⁻¹SᵀW⁻¹ŷ. During backtesting also compute the Base, Bottom-up and OLS versions and their accuracy so they can be compared.
3. Coherence test: the departments must sum to the total within 0.01%.

**80% ranges.** For each series, take the RMSE of the selected model's backtest log errors in the horizon bands 1–3, 4–6 and 7–12. Then lower/upper = forecast × exp(∓1.2816 × σ_band).

**Monitoring new data (FR15, FR16).** Write a function that appends new months to an existing dataset. It must:
- Validate and clean the new rows. The cleaning uses the existing history for the rolling median, so outliers in the new rows can be detected.
- Reject months that already exist, unless the user confirms replacing them.

Write a second function that compares each new actual value with the forecast the **previous active run** made for that month. If the actual is outside the 80% range, it returns an alert: series, month, actual, forecast, lower, upper, % difference, and direction (above or below).

**Temporal views.** Quarterly and annual values are sums of the reconciled monthly values. For a quarter or year that is partly in the past, add the actual revenue for the completed months and label the period "projection".

**Performance (NFR2).** A full train on 10 years × ~10 series must finish in under 5 minutes on a normal laptop. Print the timing.

**Phase 2 tests:** the cleaning acceptance test above, validation of the bad files, forecast shape and positivity, coherence, intervals containing the point forecast, and the temporal sums.

## Phase 3: Database (Table 3.8, Figure 3.8)

There are seven tables: users, datasets, revenue_records, model_runs, model_metrics, forecasts and audit_log, with the keys given in the report. Also store each dataset's currency and its cleaning report as JSON. `model_runs` stores the status (queued/running/succeeded/failed), timing, reconciliation method, the chosen model per series and an `is_active` flag. A run is made active **only after it succeeds**. A failed run leaves the previous active forecasts untouched (NFR4).

## Phase 4: Web application (FR1–FR14, Table 3.6 permissions)

**Roles:** Administrator, Finance Manager, Budget Analyst, Head of Department (tied to one department), Management. Enforce permissions **on the server** with a decorator on every route, exactly per Table 3.6. A Head of Department asking for another department's data, by URL or by export, gets 403.

**Pages** (FR1–FR16):
- **Log in / log out.** Sessions time out after 30 minutes of inactivity (FR1).
- **Change password** (FR14).
- **Users (admin):** create, edit, deactivate; assign a role, and a department for a Head of Department (FR2).
- **Audit log (admin)** (FR13). Log the following: log-in (success and failure), upload, training start/finish/failure, and user changes.
- **Upload (finance manager)** (FR3–FR6). The form takes a dataset name, currency (NGN/USD) and a file. On failure, show the error and a downloadable template. On success, show the cleaning report.
- **Add new months (finance manager)** (FR15). Pick an existing dataset, upload a file with the new months, and see a cleaning report for the new rows. Retraining then starts automatically, and alerts are computed against the previous active run.
- **Alerts** (FR16). A list of alerts with filters by series, plus a count badge in the menu. A Head of Department sees alerts for their own department only. Each alert links to that series on the dashboard, where the alert month is marked on the chart. Show this note on the page: "an 80% range is expected to miss about 1 month in 5, so an alert means *check this*, not *this is an error*." Log alerts in the audit log.
- **Train / retrain (finance manager)** (FR7, FR8). Run training in a background thread with a status page that polls. This is the retrain-on-upload layer: any new upload can be trained and becomes the active forecast.
- **Dashboard** (FR9, FR10; layout as in Figure 3.7):
  - Selectors: dataset; period (monthly/quarterly/annual); series (total or a department). A Head of Department sees only their own department.
  - Summary cards: next month, next quarter, next 12 months.
  - A Chart.js chart showing history, forecast and the 80% range.
  - A chart of each department's share of the forecast.
  - A forecast table.
- **Model performance (finance manager, budget analyst)** (FR11): metrics per model and series, the chosen model highlighted, the comparison with the baseline, and the reconciliation comparison.
- **Export CSV and print view** (FR12), respecting the role scope.

**Usability (NFR3):** plain-language labels, formatted currency (₦ or $), and clear error messages. The interface should be clean and simple. Seed the first admin with `scripts/create_admin.py`, which prompts for a password. There must be no hard-coded default password.

**Phase 4 tests:** a test client checks every route for every role (allowed vs 403), HOD isolation, upload validation errors, CSRF, password hashing (no plain text in the DB), and that a failed run keeps the old active run. Add FR15/FR16 tests: appending the 2025 months works, duplicate months are rejected, the shock file raises alerts for Pharmacy and the total in Mar–Apr 2025, the normal file raises few or no alerts, and a Head of Department sees only their own department's alerts.

## Security requirements (very important; they apply to every phase)

This system holds a hospital's financial data, so security is not optional. Implement all of the following, explain each one in `HOW_IT_WORKS.md`, and test each one.

**Authentication and sessions**
- Hash passwords with werkzeug (pbkdf2/scrypt, salted). Never store, log or display plain passwords.
- Password policy: at least 8 characters, with letters and numbers. A new user must change their password at first log-in.
- Lock an account for 15 minutes after 5 failed log-ins in a row. Log every failed log-in. Show the same error message for a wrong username and a wrong password, so attackers can't tell which one was wrong.
- Session cookies must be `HttpOnly` and `SameSite=Lax`, and `Secure` when HTTPS is on. Sessions time out after 30 minutes idle. Regenerate the session at log-in. Log-out clears the session.
- The `SECRET_KEY` is generated randomly on first run and stored in an instance config file that is git-ignored. It is never hard-coded and never committed.
- A deactivated user is logged out at their next request.

**Access control**
- Every route has an explicit role decorator. Deny by default: a route without one must fail a test.
- Check ownership and scope on every data request, including dataset IDs, run IDs, department names, export URLs and API/JSON endpoints used by the charts. A Head of Department changing a URL or a query parameter must get 403, never another department's data.
- Only an admin can create users or change roles. An admin cannot deactivate the last active admin.

**Input and output safety**
- Use parameterised SQL queries only, with no string-built SQL. This prevents SQL injection.
- Keep Jinja auto-escaping on. Never use `|safe` on user data. Pass chart data with `tojson`. This prevents cross-site scripting (XSS).
- Uploads:
  - `.csv` only, maximum 10 MB (`MAX_CONTENT_LENGTH`).
  - Filenames are sanitised with `secure_filename`, and stored files are renamed to random names outside the static folder. This prevents path traversal.
  - Files are parsed with pandas only and never executed.
  - Reject files with too many rows or columns.
- Exported CSVs must neutralise cells beginning with `=`, `+`, `-` or `@`. This prevents CSV/formula injection when the file is opened in Excel.
- CSRF protection on every form and every POST request.

**HTTP and errors**
- Debug mode off by default. Custom 403, 404, 413 and 500 pages that never show stack traces or file paths.
- Security headers on every response:
  - `Content-Security-Policy`: self only, no inline scripts. Move the JavaScript into static files. This works because Chart.js is local.
  - `X-Content-Type-Options: nosniff`
  - `X-Frame-Options: DENY`
  - `Referrer-Policy: same-origin`
  - Cache-Control `no-store` on data pages.
- Bind to `127.0.0.1` by default. The README explains how to run it on the hospital network behind HTTPS, and says HTTPS is required in that case.

**Data protection**
- The database file and uploads live in an `instance/` folder that is git-ignored. `.gitignore` must also cover `data/private/`, `instance/`, `*.db` and the secret key.
- The audit log records log-ins, failed log-ins, lock-outs, uploads, training, alerts, exports and user/role changes. Each entry has the user, the time and the IP address. Audit entries cannot be edited or deleted through the app.
- Never send data to any external service, and no analytics.
- Provide a simple backup script that copies the database to a dated file, documented in the README.

**Checks**
- Add security tests:
  - SQL-injection strings in log-in and forms.
  - An XSS payload in a department name and a dataset name, which must render escaped.
  - CSRF missing → rejected.
  - Lock-out after 5 failures.
  - Every role × route matrix.
  - HOD URL tampering → 403.
  - An oversized/non-CSV upload is rejected.
  - Formula injection is neutralised in exports.
  - The security headers are present.
  - No plain-text passwords in the DB.
- Run `bandit -r app engine` and `pip-audit`. Fix the high and medium findings. Save both reports to `reports/security/` and list any remaining findings, with the reason they were left, in `CHAPTER4_NOTES.md`.

## Phase 5: Evaluation and Chapter 4 material

1. `scripts/run_evaluation.py` runs the full pipeline on TH01 (main), TH01_raw (cleaning demo) and MD_H09 (real data). It then runs the add-new-months demo: train to Dec 2024, add the normal 2025 months, and record how many alerts fire and the share of 2025 actuals that fall inside the 80% range (the coverage, which should be near 80%). It repeats this with the shock file. It saves to `reports/`:
   - The metrics tables.
   - The selected model per series.
   - The reconciliation comparison.
   - The cleaning report for TH01_raw.
   - Runtimes.
   - Figures: actual vs forecast with ranges for the total and 2–3 departments, and a bar chart of MASE by model.
2. `scripts/take_screenshots.py` (Playwright) captures every page for each relevant role, including the HOD view and a 403 example, into `reports/screenshots/`.
3. A **test results table** (`reports/test_results.csv`) with columns: Test ID, Requirement (FR/NFR), Description, Expected, Actual, Pass/Fail. Build it from the real pytest results.
4. `CHAPTER4_NOTES.md` covers:
   - Implementation summary per module.
   - Deviations from the design.
   - Key results, with numbers taken only from `reports/`.
   - Limitations observed.
   - The system requirements to install/run.
5. `HOW_IT_WORKS.md` explains the system for my defence, in plain language. For each module (cleaning, features, each model, backtesting, selection, reconciliation, ranges, database, roles/RBAC, upload→retrain flow) it gives:
   - What the module does.
   - Why it was done that way.
   - The file and function names.
   - One small worked example using real numbers from the TH01 run.
   - Two or three questions an examiner might ask, with short answers.
6. `README.md` covers installation and running on Windows: venv, `pip install -r requirements.txt`, create admin, run, and a step-by-step demo script I can follow during my defence.

## Definition of done

- All phases pass their tests.
- The app runs offline with `python run.py` (or `flask run`) on Windows.
- A clean clone plus the README steps works.
- Every FR1–FR16 and NFR1–NFR8 can be demonstrated, and `CHAPTER4_NOTES.md` maps each one to where it is implemented and tested.
