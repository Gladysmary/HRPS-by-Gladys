# Chapter 4 notes

These notes are filled in phase by phase. All numbers come from code that was actually run.

## Implementation summary

### Phase 1: Demo upload files
- `scripts/make_demo_uploads.py` builds 13 upload files in `data/uploads/` from `starter_data/`. All of them use the Table 3.7 template (`date, department, revenue[, payer_type]`). `data/uploads/README.md` lists what each file is for.
- Environment used: Python 3.14.0 on Windows 10, with pandas 3.1.2 and NumPy 2.5.5.

### Phase 2: Forecasting engine (`engine/`)
- `cleaning.py` handles validation (FR4: aliases, date/number checks, 36-month rule, row/column limits) and cleaning (FR5). It produces a cleaning report with counts and a list of changed cells. `clean_new_months` cleans appended months against the stored history.
- `features.py` loads the macro files and builds the direct-strategy feature table (origin-only exogenous values).
- `models.py` contains SeasonalNaive, HoltWinters, Sarima, RandomForest and XGBoost, which share one `fit(Y, exog)` / `predict(horizon)` interface.
- `backtest.py` runs rolling origins, computes MAE/RMSE/MAPE/MASE, selects a model per series and compares reconciliation methods.
- `reconcile.py` implements the summing matrix and the Base, Bottom-up, OLS and WLS (structural) methods.
- `intervals.py` computes the RMSE of log errors in horizon bands 1–3, 4–6 and 7–12, and the 80% ranges.
- `pipeline.py` contains `run_pipeline`, `temporal_view`, `append_new_months`, `compute_alerts` and a command-line entry that prints timings.
- **Timing (NFR2), TH01 (120 months × 9 series, all 5 models):** 153.1 s in total (backtest 131.7 s, final fit 21.4 s). In the backtest: SARIMA 73.1 s, Random Forest 43.8 s, XGBoost 8.3 s, Holt-Winters 5.8 s, seasonal naive 0.0 s. Measured with `python -m engine.pipeline data/uploads/TH01_upload.csv` on the development laptop.

### Phase 3: Database (`db/`)
- **Database library:** plain Python `sqlite3`, chosen over Flask-SQLAlchemy so that every query is visible SQL with `?` placeholders.
- **`schema.sql`** defines the seven tables of Table 3.8:
  - users, datasets, revenue_records (PK dataset_id, month, department), model_runs, model_metrics, forecasts and audit_log.
  - Foreign keys are on.
  - CHECK constraints cover the role list, the currency (NGN/USD), revenue > 0, a department required for a Head of Department, and "an active run must have succeeded".
  - A partial unique index allows only one active run per dataset.
  - Two triggers block UPDATE and DELETE on audit_log, so audit entries cannot be changed even by a bug in the app.
- **`database.py`** holds the access functions. `save_run_success` stores metrics and forecasts and switches the active run in **one transaction**, so a failure part-way through saves nothing and the old run stays active (NFR4). `mark_failed` never touches the active run.
- **`training.py`** connects the engine to the database:
  - `execute_run` trains a queued run in its own connection, so it can run in a background thread. On any error it marks the run failed, keeps the previous forecasts, and logs training start, finish or failure.
  - `add_new_months` (FR15/FR16) appends the new months and computes alerts against the run that was active *before* retraining. It then logs each alert and queues a retraining run.

### Phase 4: Web application (`app/`)
- `app/__init__.py` (`create_app`) sets up:
  - a random `SECRET_KEY` in `instance/secret_key`;
  - cookie flags, a 10 MB upload limit and CSRF (Flask-WTF);
  - security headers on every response;
  - custom 400 (CSRF), 403, 404, 413 and 500 pages.
- `app/auth.py` contains:
  - the Table 3.6 permission map, and the `@requires(permission)` decorator used on every route;
  - a before-request check that **denies any route without a decorator**;
  - log-in with lock-out (5 failures → 15 minutes) and the same error message for every failure;
  - a 30-minute idle timeout, and the password policy with a forced change at first log-in.
- `app/scope.py` checks the dataset, series and alert scope on every data request. A Head of Department gets 403 for any other department, for the hospital total, or for a dataset without their department.
- `app/routes/`:
  - `admin.py`: users and the audit log.
  - `data.py`: upload, template, datasets, train, run status (polled), and add new months.
  - `dashboard.py`: the dashboard, the `/api/chart` JSON, CSV export and the print view.
  - `performance.py`: model performance.
  - `alerts.py`: alerts and the menu badge.
- Templates and static files contain no inline scripts or styles. Chart.js **4.6.3** is served from `app/static/js/chart.umd.min.js` (SHA-256 `aa7281a46b2bee72d57d87f710ff7d4e085b6c44681b0eb79556dd2513c96ea8`, downloaded from the official npm package via jsDelivr).
- Scripts: `run.py` (127.0.0.1 and debug off by default), `scripts/create_admin.py` (prompts for the password; there is no default password) and `scripts/backup_db.py` (SQLite online backup to a dated file).
- **Security scans:**
  - `bandit -r app engine db` found 0 high, 0 medium and 1 low issue (report: `reports/security/bandit_report.txt`).
  - `pip-audit` found no known vulnerabilities, in either `requirements.txt` or the installed environment (`reports/security/pip_audit_report.txt`).

### Phase 5: Evaluation and documentation
- `scripts/run_evaluation.py` runs the full pipeline (all five models) on TH01, TH01_raw and MD_H09, then the add-new-months demonstration (train to Dec 2024; add the normal or the shock 2025 months). It writes tables, figures and `worked_examples.json` to `reports/`. The whole run took 560 s; its log is in `reports/evaluation_log.txt`.
- `scripts/take_screenshots.py` (Playwright, driving the installed Microsoft Edge) creates a temporary demo instance, starts the real server and captures every page for each role, including 403 examples. Output: `reports/screenshots/`. Browser console errors are saved to `reports/screenshots/console_errors.txt`.
- `scripts/make_test_results.py` runs the whole pytest suite with JUnit XML output and writes `reports/test_results.csv` (one row per test case, mapped to FR/NFR).
- `HOW_IT_WORKS.md` (defence guide with worked examples) and `README.md` (installation, demo script, HTTPS, backup).

## Deviations from the design

| # | What changed | Why | Evidence |
|---|---|---|---|
| D1 | **Outliers are checked at department × payer-type level, before payer types are summed**, whenever the upload has a `payer_type` column. Without that column they are checked at department level. This puts the "detect outliers" step before the "aggregate" step, the reverse of the order given in the build prompt. (Section 3.3.3 does not fix the order.) | The data-entry errors are made in individual payer rows. Once payer rows are summed, a small error is hidden inside the department total and cannot pass the 2.5× rule. | In `hospital_revenue_raw.csv`, 4 of the 6 planted errors are in TH01. After summing payer types, they change the department total by ×0.833 (Maternity, May 2016), ×2.592 (Maternity, Jul 2016), ×0.278 (Laboratory, Dec 2020) and ×0.922 (Pharmacy, Dec 2023). The first and last cannot be detected at department level. The other 2 planted errors are in PVT01. So the acceptance test checks 4 errors in TH01 and all 6 across the full raw file. Result: 4 of 4 found in TH01 and 6 of 6 in the full raw file, with no false positives. |
| D2 | **Gaps are filled after outliers are corrected, not before** (steps 5–6 run before step 4). The outlier check uses observed values only, and filled values are never tested. | With fill-first, a blank cell next to a data-entry error is interpolated from the error and then wrongly flagged as an outlier itself. | With fill-first, the run on the raw file gave 2 false positives: TH01 Maternity/O&G NHIA/HMO, Aug 2016 (blank in raw; next to the ×10 error in Jul 2016), and PVT01 Laboratory Out-of-pocket, Oct 2016 (blank in raw; next to the ×0.05 error in Sep 2016). With fill-after: 4 of 4 errors found in TH01 and 6 of 6 across the full raw file, with 0 false positives (`tests/test_engine.py::test_cleaning_*`). |
| D3 | **Fewer than 3 backtest origins for short datasets.** The number of origins is min(3, ⌊(n − 24) / 12⌋), so the first training window always has at least 24 months. A warning is shown when fewer than 3 origins are used. | The design allows uploads with only 36 months. With 3 origins of 12 test months, a 36-month file would have no training data at the first origin, and a 48-month file would have only 12 months. Holt-Winters, SARIMA (with seasonal differencing) and the 12-month lag features need at least 2 years. | 120 months → 3 origins; 48 months (Demo_Hospital_5_depts) → 2 origins; 36 months → 1 origin (`test_backtest_origins`). |
| D4 | **Outliers in appended months are checked at department level** against the stored history, even if the new file has a payer_type column. | The database stores department totals only (Table 3.8: PK dataset_id, month, department), so there is no payer-level history for the rolling median. | `test_append_detects_outlier_in_new_rows`: a ×10 error in Laboratory, Jun 2025 is found and replaced. |

## Design decisions (not deviations)

- **Where alerts are stored.** Table 3.8 has seven tables and none of them is for alerts. Each add-new-months run stores its alerts as JSON in `model_runs.alerts_json`, and the cleaning report of the new months in `model_runs.new_months_report_json`. Each alert is also written to `audit_log`. This keeps the seven-table design. The trade-off is that alerts are filtered in Python rather than in SQL, which is fine at this size (at most a few hundred alerts).
- **Extra columns** beyond Table 3.8 (all within the seven tables):
  - users: `must_change_password`, `failed_logins`, `locked_until`, `session_token` (security requirements).
  - datasets: `stored_file`, `departments_json`.
  - model_runs: `trigger`, `selection_json`, `reconciliation_json`, `warnings_json`, `error_message`, `n_origins`.
  - audit_log: `username`, `ip`.
- **One session per user.** Flask keeps the session in a signed cookie. To make log-out and deactivation really end a session, each log-in stores a random token in `users.session_token`. Every request checks that the cookie's token matches. Log-out, deactivation and timeout clear it, so a copied old cookie is useless. A side effect is that logging in on a second computer ends the first session.
- **Locked accounts show the same message** as a wrong password ("Incorrect username or password."), so an attacker cannot tell that the account exists. The log-in page always explains the 5-attempt / 15-minute rule, and every lock-out is written to the audit log.
- **Permissions on pages not named in Table 3.6:**
  - the template download, the dataset list and the cleaning-report pages go with "Upload and clean revenue data" (Finance Manager);
  - the run-status page goes with "Train / retrain models";
  - the print view goes with "Export forecast report" (Finance Manager, Budget Analyst, and Head of Department for their own department).
  - Management can view the dashboard but cannot export, as in Table 3.6.
- **The Head of Department dashboard** shows only their own department. The hospital total and the department-share chart are hidden, because both would reveal other departments' figures.
- **Alert badge** = the number of alerts from the most recent add-new-months run of each dataset the user can see. The Alerts page lists all alerts, newest first.
- **Uploads** must be confirmed by the user before training starts ("Start training" on the cleaning-report page), so the cleaning report is checked first. New months retrain automatically, as the prompt specifies.
- **Chart JSON** is produced with Jinja's `htmlsafe_json_dumps`, the same function the `tojson` filter uses, so `<`, `>`, `&` and `'` in department or dataset names are escaped even inside JSON.
- **bandit B112, left as it is (low):** `engine/models.py`, SARIMA candidate loop. If one (p,q) candidate cannot be fitted, the loop skips it and the others are compared by AIC. If none can be fitted, the series is marked as failed for SARIMA, which is the intended behaviour.
- **Global ML series ID** is an integer code (0 = hospital total, then departments in alphabetical order). Trees can split on it to separate series.
- **MASE across several origins:** each absolute error is divided by the seasonal-naive (lag-12) MAE of *its own* training window, and the scaled errors are averaged over all test months of all origins.
- **Ranges for quarters and years** are the sums of the monthly lower/upper limits. This is simple, but the range is wider than a true 80% range for the sum (it assumes that errors in all months go the same way).
- **New months with missing department rows** are rejected with a message ("Mar 2025 has no row for: Pharmacy"), because a trailing gap cannot be interpolated. Months that come *before* the end of the dataset are rejected unless they replace existing months.
- **Revenue with thousands separators** (`38,542,000`) is accepted; currency signs and text are rejected.
- **Reserved name:** a department cannot be called "Hospital total", because that is the name of the top series.
- **Shock scenario.** In `TH01_new_months_2025_shock.csv`, *every* department is cut by 35% in March and April 2025. Pharmacy and the hospital total therefore both fall by exactly 35%. Cutting Pharmacy alone would lower the total by only about 9–10%, because Pharmacy is about 27% of revenue. This file is an artificial test scenario, not real data.

## Key results

All figures are taken from the files in `reports/`, produced by `scripts/run_evaluation.py` on the development laptop (Windows 10, Intel 64-bit processor, Python 3.14.0).

### Cleaning (FR5) – `reports/cleaning_summary.csv`, `reports/cleaning_report_TH01_raw.json`
| Dataset | Rows in | Duplicates removed | Values filled | Outliers replaced |
|---|---|---|---|---|
| TH01 (clean) | 2,880 | 0 | 0 | 0 |
| TH01_raw | 2,884 | 4 | 27 | 4 (all 4 planted TH01 errors; no false positives) |
| MD_H09 (real) | 1,080 | 0 | 0 | 1 (Surgery/Theatre, Apr 2020: see Limitation L3) |

Across the full raw file (3 hospitals), all 6 planted errors were found with no false positives (`test_cleaning_finds_all_six_planted_outliers_in_full_raw_file`). The COVID (Apr–May 2020), strike (Aug–Oct 2021) and 2023 dips were kept.

### Model selection and the baseline (FR7, NFR5) – `reports/selected_models_*.csv`, `reports/metrics_*.csv`
| Series | TH01 chosen model | MASE | Seasonal-naive MASE |
|---|---|---|---|
| Hospital total | XGBoost | 0.791 | 2.116 |
| Emergency (A&E) | Random Forest | 1.038 | 2.071 |
| Inpatient/Wards | XGBoost | 0.948 | 2.126 |
| Laboratory | XGBoost | 1.100 | 2.002 |
| Maternity/O&G | XGBoost | 0.901 | 2.040 |
| Outpatient/Consult | XGBoost | 0.895 | 2.080 |
| Pharmacy | XGBoost | 0.799 | 1.979 |
| Radiology/Imaging | XGBoost | 0.952 | 2.383 |
| Surgery/Theatre | XGBoost | 1.065 | 2.243 |

- **TH01:** the selected model beats the seasonal naive baseline for **9 of 9** series. XGBoost is chosen for 8 series and Random Forest for 1. Statistical models (Holt-Winters, SARIMA) had MASE of 1.06–1.63, between the ML models and the baseline (`reports/figures/mase_by_model_TH01.png`).
- **TH01_raw** (after cleaning): 9 of 9 beat the baseline. The chosen models are almost the same as for TH01 (Random Forest for Emergency and Laboratory, XGBoost elsewhere), and the MASE values are close (e.g. total 0.789 against 0.791). This shows that the cleaning restored the data well enough for modelling.
- **MD_H09 (real data, USD, Nigerian macro features dropped):** **10 of 10** series beat the baseline. The chosen models are more varied: XGBoost ×5, SARIMA ×3 (including the total, MASE 0.736 against 1.152) and Holt-Winters ×2. On real, smoother data the statistical models are competitive.
- **TH01 trained to Dec 2024:** 9 of 9 beat the baseline, with Holt-Winters ×4, SARIMA ×2, Random Forest ×2 and XGBoost ×1. Which model wins depends on the test period.
- Pharmacy (TH01) in detail: XGBoost MAE ₦2.85m, MAPE 7.3%, MASE 0.799, against seasonal naive MAE ₦7.19m, MAPE 17.0%, MASE 1.979.

### Reconciliation (FR8) – `reports/reconciliation_summary.csv`
Average MASE over all series in the backtest (the base forecasts are the selected models):

| Dataset | Base | Bottom-up | OLS | WLS (used) | WLS, total only |
|---|---|---|---|---|---|
| TH01 | 0.9433 | 0.9435 | 0.9587 | 0.9488 | 0.7902 (base 0.7914) |
| TH01_raw | 0.9538 | 0.9554 | 0.9609 | 0.9524 | 0.7921 (base 0.7889) |
| MD_H09 | 0.6669 | 0.6611 | 0.7174 | 0.6773 | 0.6981 (base 0.7363) |

- Reconciliation changes accuracy only slightly: at most ±0.05 MASE, and usually much less.
- WLS was not the most accurate method on average. It was slightly behind the base forecasts on TH01 and behind Bottom-up on MD_H09. It did improve the total on TH01 and MD_H09.
- Its value is **coherence**: the final forecasts add up exactly (gap below 0.01%; tested).
- This should be reported as found. The design choice of WLS is not supported by a clear accuracy gain in this data.

### Forecast ranges and monitoring (FR8, FR15, FR16) – `reports/monitoring_summary.csv`
| Scenario (trained to Dec 2024, all 5 models) | Comparisons | Alerts | Above | Below | Coverage |
|---|---|---|---|---|---|
| Normal 2025 months | 108 | 62 | 62 | 0 | 42.6% |
| Artificial shock (all departments −35%, Mar–Apr 2025) | 108 | 66 | 50 | 16 | 38.9% |

- In the shock scenario, 16 of the 18 shocked series-months fell below the range. This includes **Pharmacy and the hospital total in both March and April 2025**: total −27.2% and −23.1%, Pharmacy −27.6% and −27.4% against forecast. Emergency and Laboratory in April stayed inside their (wider, horizon 4–6) ranges.
- The normal-file coverage is far below 80% because of the January 2025 price step (Limitation L1).
- Figures: `reports/figures/monitoring_normal_2025.png` and `monitoring_shock_2025.png`.

### Runtimes (NFR2) – `reports/runtimes.csv`
| Dataset | Months × series | Total training | Backtest | Final fit | SARIMA share of backtest |
|---|---|---|---|---|---|
| TH01 | 120 × 9 | 156.0 s | 132.0 s | 24.0 s | 60.9 s |
| TH01_raw | 120 × 9 | 136.1 s | 117.6 s | 18.5 s | 67.6 s |
| MD_H09 | 120 × 10 | 130.9 s | 107.3 s | 23.6 s | 57.9 s |
| TH01 to Dec 2024 | 108 × 9 | 121.4 s | 88.3 s | 33.1 s | 47.3 s |

- All runs are well under the 5-minute limit. Cleaning took under 0.4 s.
- The 10-year, 10-series case (MD_H09) took 130.9 s.
- Page load times (NFR2, 3 seconds), from `reports/page_load_times.csv` (`scripts/measure_page_times.py`: Microsoft Edge driven by Playwright, local server, TH01 dataset with an active run, one warm-up load not counted then 5 timed loads per page; each time runs until the network is idle, which adds about 0.5 s of waiting, so the figures are on the high side):

  | Page | Median (s) | Max (s) |
  |---|---|---|
  | Dashboard, monthly, hospital total | 0.817 | 0.874 |
  | Dashboard, quarterly, hospital total | 0.890 | 0.964 |
  | Dashboard, annual, hospital total | 1.083 | 1.661 |
  | Dashboard, monthly, Pharmacy | 0.991 | 1.407 |
  | Alerts | 0.722 | 0.779 |
  | Model performance | 0.648 | 0.651 |
  | Print view, quarterly | 1.183 | 3.893 |
  | Dashboard, Head of Department | 0.878 | 1.329 |

  Every median is under 1.2 s. 39 of the 40 timed loads were under 3 s; one of the five print-view loads took 3.9 s. The other four print-view loads were close to 1.2 s, so this looks like a one-off delay on the laptop rather than a slow page, but it is reported as measured. The print view is not part of the everyday dashboard.

### Tests – `reports/test_results.csv`
All test results come from one full run of `python scripts/make_test_results.py`, which runs pytest and reads its JUnit XML (`reports/pytest_results.xml`) to build `reports/test_results.csv` (Test ID, Requirement, Description, Expected, Actual, Pass/Fail).

**Result: 139 test cases, 139 passed, 0 failed** (pytest: "139 passed in 386.24s"). The full log is in `reports/make_test_results_log.txt`.

| Test file | Test cases |
|---|---|
| `tests/test_database.py` | 13 |
| `tests/test_demo_uploads.py` | 9 |
| `tests/test_engine.py` | 33 |
| `tests/test_security.py` | 42 |
| `tests/test_web.py` | 42 |

Test cases per requirement (a case that covers two requirements is counted under both; SEC means the security requirements in the prompt):

| Requirement | Test cases | Passed |
|---|---|---|
| FR1 | 8 | 8 |
| FR2 | 5 | 5 |
| FR3 | 5 | 5 |
| FR4 | 16 | 16 |
| FR5 | 7 | 7 |
| FR6 | 4 | 4 |
| FR7 | 5 | 5 |
| FR8 | 7 | 7 |
| FR9 | 3 | 3 |
| FR10 | 13 | 13 |
| FR11 | 1 | 1 |
| FR12 | 2 | 2 |
| FR13 | 4 | 4 |
| FR14 | 1 | 1 |
| FR15 | 8 | 8 |
| FR16 | 10 | 10 |
| NFR1 | 11 | 11 |
| NFR2 | 1 | 1 |
| NFR4 | 5 | 5 |
| NFR5 | 2 | 2 |
| NFR6 | 1 | 1 |
| NFR8 | 2 | 2 |
| SEC | 44 | 44 |

NFR3 (usability) and NFR7 (maintainability) are tested only in part (for example, clear upload error messages), and the look of the pages is not tested automatically. These are shown by the screenshots in `reports/screenshots/` (34 pages, no Content-Security-Policy violations in the browser console) and by the code structure.

### Security scans – `reports/security/`
- `bandit -r app engine db`: 0 high, 0 medium, 1 low (B112, explained under Design decisions).
- `pip-audit`: no known vulnerabilities in `requirements.txt` or the installed environment.

## Requirement traceability (FR1–FR16, NFR1–NFR8)

| Req | Implemented in | Tested by (`tests/`) |
|---|---|---|
| FR1 Log in/out, session expiry | `app/auth.py` (`login`, `logout`, `install`: 30-minute idle timeout) | `test_security.py::test_session_times_out_after_30_minutes`, `test_every_role_can_log_out`, `test_logout_clears_session...`, `test_web.py::test_logged_out_user_is_sent_to_login` |
| FR2 Manage users and roles | `app/routes/admin.py` (`new_user`, `edit_user`); `db/schema.sql` users | `test_security.py::test_only_admin_creates_users...`, `test_deactivated_user...`, `test_last_active_admin...`; `test_database.py::test_head_of_department_needs_department` |
| FR3 Upload CSV | `app/routes/data.py::upload`, `save_and_read_upload` | `test_web.py::test_upload_success_shows_cleaning_report`; `test_demo_uploads.py` |
| FR4 Reject bad files, template | `engine/cleaning.py::validate`; `data.template` | `test_engine.py::test_bad_files_are_rejected...`; `test_web.py::test_upload_validation_errors_show_message_and_template` |
| FR5 Cleaning and report | `engine/cleaning.py::clean`, `detect_outliers`; `_cleaning_report.html` | `test_engine.py::test_cleaning_acceptance_TH01_raw`, `test_cleaning_finds_all_six...`, `test_genuine_shocks_survive_cleaning` |
| FR6 Store dataset and report | `db/database.py::create_dataset` | `test_database.py::test_dataset_round_trip` |
| FR7 Train 5 models, backtest, select by MASE | `engine/models.py`, `engine/backtest.py`; `data.train` (background thread) | `test_engine.py::test_backtest_selection_and_baseline_comparison`; `test_web.py::test_train_from_web_makes_run_active` |
| FR8 12-month forecasts, reconciled, 80% range | `engine/pipeline.py::run_pipeline`, `reconcile.py`, `intervals.py` | `test_engine.py::test_forecast_shape...`, `test_reconciled_forecasts_are_coherent`, `test_ranges_contain_point_forecast` |
| FR9 Monthly/quarterly/annual views and chart | `engine/pipeline.py::temporal_view`; `app/routes/dashboard.py`; `static/js/dashboard.js` | `test_engine.py::test_temporal_*`; `test_web.py::test_dashboard_parts` |
| FR10 HOD sees own department only | `app/scope.py` | `test_web.py::test_hod_*` (16 cases) |
| FR11 Model performance | `app/routes/performance.py` | `test_web.py::test_performance_page` |
| FR12 Export CSV and print | `dashboard.export_csv`, `print_view` | `test_web.py::test_export_and_print`; `test_security.py::test_formula_injection...` |
| FR13 Audit log | `db.audit`, `admin.audit`; triggers in `schema.sql` | `test_database.py::test_audit_log_cannot_be_changed_or_deleted`; `test_security.py::test_user_changes_are_audited`, `test_failed_and_successful_logins...` |
| FR14 Change own password | `auth.change_password` | `test_security.py::test_password_policy_and_first_login_change` |
| FR15 Add new months, clean, retrain | `engine/pipeline.py::append_new_months`; `db/training.py::add_new_months`; `data.new_months` | `test_engine.py::test_append_*`; `test_web.py::test_append_2025_months_through_web`, `test_duplicate_months_rejected...` |
| FR16 Alerts outside the 80% range | `engine/pipeline.py::compute_alerts`; `app/routes/alerts.py`; badge; chart marker | `test_engine.py`/`test_web.py::test_shock_file_raises_alerts...`, `test_hod_sees_only_own_alerts`, `test_alert_badge_in_menu`, `test_alert_links_to_marked_chart` |
| NFR1 Security (hashing, RBAC) | `app/auth.py` (`@requires`, deny by default), werkzeug hashing | `test_web.py::test_role_route_matrix` (5 roles × every route), `test_route_without_decorator_is_denied`; `test_security.py` |
| NFR2 Performance | Engine; timing printed by `python -m engine.pipeline`; `scripts/measure_page_times.py` | `test_engine.py::test_training_time_under_5_minutes`; `reports/runtimes.csv`; `reports/page_load_times.csv` (39 of 40 page loads under 3 s) |
| NFR3 Usability | Plain-language templates, ₦/$ formatting (`app/formatting.py`), clear errors, help notes | `test_web.py::test_upload_validation_errors...`, `test_dashboard_parts`; screenshots |
| NFR4 Reliability | `db/database.py::save_run_success` (one transaction), `mark_failed`; `db/training.py::execute_run` | `test_database.py::test_failed_run_keeps...`, `test_failure_while_saving_rolls_back`; `test_web.py::test_failed_run_from_web...` |
| NFR5 Accuracy vs baseline | `backtest.evaluate` (`beats_baseline`); performance page | `test_engine.py::test_backtest_selection_and_baseline_comparison`; `test_web.py::test_performance_page` |
| NFR6 Portability, offline | Pure Python + SQLite; local Chart.js; `requirements.txt` | `test_security.py::test_no_external_resources` |
| NFR7 Maintainability | Separate modules: `engine/` (cleaning, models, reconcile…), `db/`, `app/`; commented code | Module structure; each module has its own tests |
| NFR8 Confidentiality | 127.0.0.1 by default; no external calls; git-ignored `instance/` and `data/private/` | `test_security.py::test_server_binds_to_localhost_by_default`, `test_no_external_resources`, `test_secret_key_is_random...` |

## Limitations observed

- **L1. A price step larger than any in the training data cannot be foreseen.** In the synthetic data, prices rise each January by 70–95% of the previous year's average inflation. From Dec 2024 to Jan 2025, TH01 total revenue rose by 35.6%, after 2024's average inflation of 33.2%. The January rises in 2017–2024 were 11.8%–18.8%. In the add-new-months demo, all five models were trained on Jan 2016–Dec 2024. The "normal" 2025 file then fell outside the 80% range in 62 of 108 series-months (9 series × 12 months), and **all 62 were above the range**. Example: total for Jan 2025 forecast ₦145.9m, range ₦139.1m–₦153.1m, actual ₦172.8m. The prompt expected few alerts and coverage near 80%. That did not happen, and after discussion it was agreed to report this as a finding, not to change the method. The alerts are correct: they flag a genuine, unusual rise that a finance manager should notice. Once the 2025 months are added and the models retrained, the new level is learned (FR15). The final figures from `scripts/run_evaluation.py` are: 108 comparisons, 62 alerts (62 above, 0 below), **coverage 42.6%** (`reports/monitoring_summary.csv`). By series, coverage ranged from 16.7% (Surgery/Theatre) to 75.0% (Outpatient/Consult) (`reports/monitoring_coverage_by_series.csv`).
- **L2. Ranges for quarters and years** are sums of monthly limits, so they are wider than a true 80% range (see Design decisions).

- **L3. On real data, the cleaning rule removed one genuine shock.** In MD_H09 (Maryland), Surgery/Theatre fell from $27.3m (Mar 2020) to **$13.3m in April 2020** (COVID: elective surgery cancelled) and $17.3m in May 2020. April was 2.53× below its local median of $33.7m, with robust z = −11.5. That is just over the 2.5× limit, so it was treated as a data-entry error and replaced with $33.7m. The synthetic COVID shock (−40%) was designed to stay inside the rule; this real one (−60%) did not. The change is visible in the cleaning report, so a user can spot it. The rule is applied exactly as designed; a future version could let the user confirm or undo flagged values.
- **L4. The data is mostly synthetic.** Accuracy on TH01 reflects the generator's assumptions (Table 3.5), not real Nigerian hospital behaviour. The Maryland data is real but comes from a regulated US global-budget system and is smoother. The system is ready for real Nigerian data (`data/private/`), but no such data was available.
- **L5. Reconciliation brought no clear accuracy gain** (see Key results). It is kept for coherence.
- **L6. Holt-Winters on the TH01 total settled at α ≈ 1, β ≈ 0, γ ≈ 0** (level follows the latest month; trend and seasonal pattern fixed). The model is valid, but it behaves almost like a random walk with a fixed seasonal pattern, which explains why it trails the ML models on this data.
- **L7. Single-user scale.** The built-in threaded server and SQLite suit one finance office. Many simultaneous users would need a production WSGI server, and training runs one at a time per dataset (a second run is refused while one is queued or running).

## System requirements

**To run (production use)**
- Windows 10/11, Linux or macOS; Python 3.10 or later (developed and tested with Python 3.14.0 on Windows 10 Pro, Intel 64-bit).
- 4 GB RAM or more. Training peaks at about 200–300 MB. About 1 GB of disk space (Python packages about 600 MB; the database is a few MB per dataset).
- A modern browser (Edge, Chrome, Firefox). No internet connection is needed after installation.
- Python packages (pinned in `requirements.txt`): pandas 3.1.2, NumPy 2.5.5, SciPy 1.18.1, statsmodels 0.15.0, scikit-learn 1.10.0, XGBoost 3.4.1, Flask 3.1.3, Flask-WTF 1.3.0, Werkzeug 3.1.9, matplotlib 3.11.2, pytest 9.2.0. Chart.js 4.6.3 is bundled.
- Database: SQLite (built into Python), accessed with the `sqlite3` module.

**For checking and documentation (`requirements-dev.txt`, plus Playwright)**
- bandit 1.9.4, pip-audit 2.10.1, Playwright 1.66.0 (uses the installed Microsoft Edge).

**For network use:** an HTTPS reverse proxy is required (see README §4).

