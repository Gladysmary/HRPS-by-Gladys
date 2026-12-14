# How the Hospital Revenue Prediction System works

A plain-language guide for the project defence. For each part of the system it gives:
- what the part does;
- why it was done that way;
- where the code is;
- a small worked example with **real numbers from the TH01 run** (`scripts/run_evaluation.py` → `reports/worked_examples.json` and the CSV files in `reports/`);
- questions an examiner might ask, with short answers.

Money is in Naira (₦). "TH01" is the synthetic teaching hospital: Jan 2016 – Dec 2025, 8 departments plus the hospital total, so 9 series.

---

## The whole flow in one picture

```
 Finance manager uploads CSV
        │
        ▼
 Validation (FR4) ──fail──► clear error + template
        │ ok
        ▼
 Cleaning (FR5) ──► cleaning report, stored with the dataset (FR6)
        │
        ▼  "Start training" (background thread)
 Hierarchy: 8 departments + hospital total = 9 series
        │
        ▼
 Backtest 5 models at 3 rolling origins ──► MAE, RMSE, MAPE, MASE (FR7)
        │
        ▼
 Pick lowest-MASE model per series ──► refit on all data ──► 12-month base forecasts
        │
        ▼
 WLS reconciliation (departments add up to total) ──► 80% ranges (FR8)
        │
        ▼
 Saved as the ACTIVE run (only if everything succeeded, NFR4)
        │
        ▼
 Dashboard / performance / export, filtered by role (FR9–FR12)

 Later: "Add new months" ──► clean new rows ──► compare with active forecasts ──► alerts (FR16)
                         └──► retrain automatically (FR15)
```

---

## 1. Validation and cleaning

**What it does.**
*Validation* checks the uploaded table:
- the columns date, department and revenue must be present (common alternative names such as `month`, `dept` and `revenue_ngn` are accepted);
- every date must be readable, and every revenue value must be a number;
- there must be at least 36 months;
- there are limits on file rows and columns.

*Cleaning* then:
1. removes exact duplicate rows;
2. adds up the rows to month × department × payer type;
3. inserts missing months;
4. fills gaps by straight-line interpolation of log revenue;
5. finds data-entry errors;
6. replaces each error with the local median.

Finally payer types are summed to give month × department.

**How an error is recognised.** For each month we compare log revenue with the *median of the 13 months around it* (6 before, the month itself, 6 after). That gives a "log deviation". The deviations of the series are turned into a **robust z-score**, using the median and MAD (median absolute deviation) rather than the mean and standard deviation, because one huge error would distort a mean. A value is an error **only if** both conditions hold:
- its robust z-score is above 4, **and**
- it is more than 2.5 times above or below the local median.

Values of zero or less are also errors.

**Why.** The double rule keeps genuine shocks. A strike that cuts revenue by 30% is unusual, so its z-score may be high, but 0.7 of normal is not 2.5 times off. A typing error with an extra zero (×10) or a missing digit (×0.05) fails both tests.

Two changes from the design, recorded in CHAPTER4_NOTES.md:
- **D1:** errors are checked per department *and payer type* before summing. Some planted errors were in small payer rows and became invisible once summed.
- **D2:** gaps are filled *after* errors are corrected, so a filled value is never interpolated from an error.

**Where.** `engine/cleaning.py`: `validate()`, `clean()`, `detect_outliers()`, `_fill_gaps()`, and `clean_new_months()` for appended months.

**Worked example (TH01_raw).**
- The file had 2,884 rows. Cleaning removed **4 duplicate rows**, filled **27 missing values** and replaced **4 data-entry errors**.
- One of the errors: Laboratory, Out-of-pocket, December 2020 was ₦378,051.66. The local median of the 13 months around it was ₦9,281,043.64. The value is **24.5× below** the local median, with a robust z-score of **−33.2**. Both conditions hold, so it was replaced by ₦9,281,043.64.
- The COVID months (Apr–May 2020), the strike (Aug–Oct 2021) and the 2023 shock were **not** touched.
- The same check on the full raw file found all 6 planted errors with no false positives.

**Examiner questions.**
- *Why not just remove values more than 3 standard deviations away?* The mean and standard deviation are themselves pulled by the error and by trend and seasonality. The local median follows the trend and season, and the MAD is not affected by a few extreme values.
- *Could it delete a real shock?* Yes, if a real change is more than 2.5× and very unusual. This happened once in the real Maryland data: Surgery in April 2020, during COVID, was 2.53× below normal and was replaced (Limitation L3). Every change is listed in the cleaning report so the user can see it.
- *Why log revenue?* On the log scale a rise of ×2 and a fall of ×0.5 are the same distance, and growth becomes a straight line, so interpolation and medians behave sensibly.

---

## 2. Features (for the machine learning models)

**What it does.** It turns the time series into a table. Each row describes what was known at a forecast *origin* month t, for one series and one horizon h (1–12 months ahead). The target is the change in log revenue: log y(t+h) − log y(t).

| Feature | Meaning |
|---|---|
| d1, d2, d3, d12 | change in log revenue over the last 1, 2, 3 and 12 months |
| seas | log revenue of the target month **one year earlier**, relative to now |
| roll3, roll12 | the 3- and 12-month average, relative to now |
| tmonth, tsin, tcos | calendar month of the target month, and its sine/cosine (so December is next to January) |
| h | how many months ahead |
| sid | series ID (which department, or the total) |
| infl, fx12 | inflation and the 12-month change in the ₦/US$ rate **at the origin** |

**Why.**
- *Changes rather than levels* let one model serve small and large departments, and work at any price level. This matters with Nigeria's inflation.
- *Exogenous values only at the origin:* at forecast time we do not know future inflation. Using it would be "leakage", which makes backtests look better than reality.
- For USD data (Maryland), the Nigerian features are dropped and a warning is recorded.
- If the data runs past the end of the macro files, the last value is carried forward, with a warning.

**Where.** `engine/features.py`: `load_macro()`, `macro_features()`, `build_rows()`.

**Worked example.** The prediction row for **Pharmacy, origin December 2025, h = 1** (forecasting January 2026). Pharmacy in December 2025 was ₦43,966,874.

| Feature | Value | Meaning |
|---|---|---|
| d1 | −0.197 | December was about 18% below November |
| d12 | +0.199 | up about 22% on December 2024 |
| seas | +0.060 | January 2025 was about 6% above December 2025 |
| roll3 | +0.126 | the 3-month average is above the latest value |
| tmonth, tsin, tcos | 1, 0.50, 0.87 | the target month is January |
| infl | 15.15 | NBS year-on-year inflation, December 2025 |
| fx12 | −0.068 | the Naira strengthened about 6.6% against the dollar over 2025 |

XGBoost turned this row into a base forecast of ₦50,609,139. That is a predicted change of log(50.61 / 43.97) = +0.141, about +15%. It reflects the usual January price review.

**Examiner questions.**
- *What is the direct strategy?* One model predicts every horizon directly, with h as an input. The alternative (recursive) predicts one month, feeds it back in and repeats, so errors compound.
- *Why is the series ID a number?* Trees split on thresholds, so they can still isolate each series. It keeps the table simple.
- *What is a global model?* One model trained on all 9 series together. It sees 9 times more examples, and patterns such as "January rises" are shared.

---

## 3. The five models

All five share the same interface: `fit(Y, exog)` and then `predict(12)`. This matches the class diagram (Figure 3.5). File: `engine/models.py`.

| Model | Class | How it forecasts |
|---|---|---|
| Seasonal naive (baseline) | `SeasonalNaive` | the same month last year |
| Holt-Winters | `HoltWinters` | damped additive trend + additive 12-month seasonality, on log revenue (statsmodels `ExponentialSmoothing`) |
| SARIMA | `Sarima` | SARIMA(p,1,q)(0,1,1)₁₂ on log revenue; (p,q) chosen by lowest AIC from (0,1), (1,1), (1,0) |
| Random Forest | `RandomForest` | 300 trees, global, direct strategy, the features above |
| XGBoost | `XGBoost` | 400 boosting rounds, depth 4, learning rate 0.04, global, direct strategy |

All models use fixed random seeds (`SEED = 42`), so the same data always gives the same forecasts.

**Worked examples (TH01, hospital total, all data to Dec 2025).**
- **Seasonal naive:** the forecast for January 2026 is simply the actual for January 2025: **₦172,750,928**.
- **Holt-Winters** estimated α ≈ 1.00 (the level follows the latest month), β ≈ 0 (the trend is very stable), γ ≈ 0 (a fixed seasonal pattern) and damping φ = 0.995.
- **SARIMA:** AIC chose **(p,q) = (1,1)**, i.e. SARIMA(1,1,1)(0,1,1)₁₂, with AIC −212.2.
- **XGBoost** was chosen for 7 of the 9 TH01 series and Random Forest for Emergency (A&E).

**Examiner questions.**
- *Why include such a simple baseline?* A model is only useful if it beats "same month last year". MASE is measured against exactly this baseline.
- *Why the log scale for Holt-Winters and SARIMA?* An additive model on logs gives multiplicative seasonality, so seasonal swings grow with the hospital, and forecasts stay positive.
- *Why damped trend?* Without damping, a 12-month forecast extends the current trend in a straight line. Damping flattens it, which is usually more accurate.

---

## 4. Backtesting (rolling-origin evaluation)

**What it does.** Each model is trained on data up to an origin and asked to forecast the next 12 months, which are hidden. Its forecasts are then compared with what actually happened. This is done at **3 origins**, with the training window growing each time. The last test year ends at the last data month.

**Why.** It is the honest way to test forecasts. The model never sees the months it is tested on, and the test resembles real use: forecast the next year from everything known so far. A random train/test split would let the model "see the future".

**Where.** `engine/backtest.py`: `origin_ends()`, `run_backtest()`, `error_table()`, `summarise()`, `evaluate()`.

**Worked example (TH01).**

| Origin | Training data | Test months |
|---|---|---|
| 1 | Jan 2016 – Dec 2022 | Jan – Dec 2023 |
| 2 | Jan 2016 – Dec 2023 | Jan – Dec 2024 |
| 3 | Jan 2016 – Dec 2024 | Jan – Dec 2025 |

Each model is therefore scored on 36 months per series.

Short files get fewer origins, so that each training window has at least 24 months (deviation D3). The 48-month demo hospital has 2 origins.

**Metrics** (Section 2.2.9):
- MAE: the average absolute error, in ₦;
- RMSE: penalises big errors more;
- MAPE: the average % error;
- MASE: the MAE divided by the seasonal-naive MAE in the *training* data.

For Pharmacy:

| Model | MAE (₦) | MAPE | MASE |
|---|---|---|---|
| Seasonal naive | 7,187,673 | 17.0% | 1.979 |
| Holt-Winters | 4,617,688 | 11.0% | 1.286 |
| SARIMA | 4,816,783 | 11.2% | 1.325 |
| Random Forest | 3,379,382 | 8.2% | 0.936 |
| **XGBoost** | **2,852,195** | **7.3%** | **0.799** |

**Examiner questions.**
- *Why does the seasonal naive have MASE ≈ 2 and not 1?* MASE divides by the naive error *inside the training data*. In the test years (2023–2025), Nigerian inflation and the price reviews were much larger than in earlier years, so "same month last year" was further off than usual. The models that follow the trend do much better.
- *Why only 3 origins?* The design fixes 3 rolling origins of 12 months each. That gives 36 test months per series, while still leaving at least 7 years of training data for TH01.

---

## 5. Model selection

**What it does.** For each series, the model with the **lowest backtest MASE** is chosen. The page also reports whether that MASE is below the seasonal-naive MASE (NFR5).

**Why MASE?** It has no units, so a ₦50m department and a ₦12m department can be compared and treated the same way. Below 1 means the model beats the naive method's in-sample error.

**Where.** `engine/backtest.py`: `evaluate()`. It is shown on the **Model performance** page (`app/routes/performance.py`).

**Worked example (TH01).**
- Hospital total: XGBoost, MASE 0.791 against 2.116 for the baseline.
- Pharmacy: XGBoost, 0.799 against 1.979.
- Emergency: Random Forest, 1.038 against 2.071.
- **All 9 series beat the baseline.** This also holds on the real Maryland data: 10 of 10 series, with SARIMA, Holt-Winters and XGBoost each chosen for some.

**Examiner questions.**
- *A selected MASE is above 1 (e.g. Laboratory 1.100). Is that bad?* It means the model's test error was a little larger than the naive method's *in-sample* error. It still beats the naive method *on the same test months* by a wide margin (1.100 against 2.002), which is the comparison that matters.
- *Is choosing per series fair?* Yes. All models are tested on exactly the same months, and the choice uses only backtest results, never the future.

---

## 6. Reconciliation (making departments add up to the total)

**What it does.** The total and the 8 departments are forecast separately, so the department forecasts do not quite add up to the total forecast. Reconciliation adjusts all 9 forecasts so that they do:

  ỹ = S (Sᵀ W⁻¹ S)⁻¹ Sᵀ W⁻¹ ŷ

- **S** (9 × 8) says "total = sum of departments".
- **WLS with structural scaling** uses W = diag(8, 1, …, 1). The total "contains" 8 departments, so its error *variance* is assumed to be 8 times that of one department, and it gets less weight per unit of error. This is the method used for the final forecasts. Bottom-up, OLS and the unreconciled base forecasts are compared in the backtest.

**Why.** Managers need one consistent set of numbers. A department plan that does not add up to the hospital plan causes conflict (limitation L2 of the existing system). WLS uses both the total and the department forecasts, rather than throwing one of them away.

**Where.** `engine/reconcile.py`: `summing_matrix()`, `reconcile()`, `coherence_error()`.

**Worked example (TH01, January 2026).**
- The 8 base department forecasts add up to ₦188,561,416. The base total forecast is ₦188,670,018, so the gap is ₦108,602.
- Minimising (total change)²/8 + Σ(department change)², subject to the forecasts adding up, gives:
  - each department **+₦6,787.6**: Pharmacy ₦50,609,139 → ₦50,615,926;
  - the total **−₦54,301**: ₦188,670,018 → **₦188,615,717**.
- Check: 8 × 6,787.6 + 54,301 = 108,602. The test confirms that the departments add up to the total within 0.01%.

**Backtest comparison** (average MASE over the 9 series, TH01):

| Method | Average MASE |
|---|---|
| Base | 0.9433 |
| Bottom-up | 0.9435 |
| WLS | 0.9488 |
| OLS | 0.9587 |

The differences are small. On the total itself WLS was slightly best (0.7902, against 0.7914 for the base forecasts). On Maryland, Bottom-up was best (0.6611, against 0.6773 for WLS). Reconciliation is used for **coherence**, not to gain accuracy, and this is reported honestly.

**Examiner questions.**
- *Why not just use bottom-up?* Bottom-up ignores the total model, which often forecasts the total well because noise averages out. WLS uses both. In our backtest the two differ by less than 0.6% in MASE, so either is defensible. WLS was the design choice.
- *Can reconciliation give negative forecasts?* In theory, yes. The pipeline checks this and stops the run with an error if it ever happens, so the old forecasts stay in use.

---

## 7. 80% forecast ranges

**What it does.**
1. For each series, take the selected model's backtest errors on the log scale: e = log(actual) − log(forecast).
2. Group them into horizon bands of 1–3, 4–6 and 7–12 months, and compute σ = the RMSE of e in each band.
3. Set lower = forecast × exp(−1.2816 σ) and upper = forecast × exp(+1.2816 σ).

1.2816 is the value that leaves 10% in each tail of a normal distribution, so 80% lies in between.

**Why.** It is simple and honest: the range is as wide as the model's *actual* past mistakes at that horizon. Working on the log scale makes the range asymmetric in ₦ (a little wider upwards), and the lower limit is always positive.

**Where.** `engine/intervals.py`: `band_sigmas()`, `add_ranges()`.

**Worked example (hospital total, January 2026, h = 1).** σ for band 1–3 = 0.1055.

| | Calculation | Result |
|---|---|---|
| Lower | ₦188,615,717 × exp(−1.2816 × 0.1055) = × 0.8735 | **₦164,762,244** |
| Upper | ₦188,615,717 × exp(+1.2816 × 0.1055) = × 1.1448 | **₦215,922,578** |

**Examiner questions.**
- *Did the ranges hold in practice?*
  - We trained on data to Dec 2024 and compared the forecasts with 2025. **42.6%** of the actuals fell inside the ranges, not 80%.
  - All 62 misses were *above* the range. In January 2025 prices jumped 35.6%, after 33% inflation in 2024. That is about twice any January rise the models had seen (Limitation L1).
  - The ranges are built from past errors, so they cannot anticipate a new kind of event. This is exactly why an alert says "check this".
- *Why not use the models' own intervals?* Random Forest and XGBoost have no built-in intervals, and one method for all five models is easier to compare and explain.

---

## 8. Temporal views (monthly, quarterly, annual)

**What it does.** Quarterly and annual figures are **sums of the reconciled monthly forecasts**, so the three views always agree. If a quarter or year is partly in the past, the actual revenue of its completed months is added, and the period is labelled **"projection"**. If part of a period is beyond the 12-month horizon, it is labelled **"incomplete"**.

**Where.** `engine/pipeline.py`: `temporal_view()`.

**Worked example.** Q1 2026 for the hospital total = ₦188,615,717 + ₦191,586,247 + ₦184,395,335 = **₦564,597,299**.

**Examiner question.** *Are the quarterly ranges exact 80% ranges?* No. They are the sums of the monthly limits, which is a little wider (more cautious) than a true 80% range for a sum. The dashboard says so.

---

## 9. Database

**What it does.** SQLite holds seven tables (Table 3.8):

| Table | Holds |
|---|---|
| users | accounts, roles, password hashes |
| datasets | each upload, with its currency and cleaning report as JSON |
| revenue_records | cleaned monthly revenue; key (dataset, month, department) |
| model_runs | each training run: status, timing, chosen models, `is_active` |
| model_metrics | MAE, RMSE, MAPE, MASE per model and series |
| forecasts | forecast, lower and upper per month and series |
| audit_log | every important action |

Alerts are stored as JSON on the run that added the new months.

**Why.** SQLite is one file on the hospital's own machine, with no database server to install. It is built into Python, and there is a simple backup script.

**Safety built into the database itself** (`db/schema.sql`):
- CHECK constraints: revenue > 0, a known role, a Head of Department must have a department, and an active run must have succeeded;
- a unique index that allows only **one active run per dataset**;
- triggers that **block any UPDATE or DELETE on audit_log**.

**Where.** `db/schema.sql`, `db/database.py`, `db/training.py`.

**Worked example (TH01).**
- A successful run stores **45 metric rows** (5 models × 9 series) and **108 forecast rows** (12 months × 9 series).
- `save_run_success()` writes them **and** switches the active run inside *one transaction*.
- If anything fails half-way (tested by forcing a missing value), nothing is saved and the previous run stays active (NFR4).

**Examiner questions.**
- *What stops SQL injection?* Every query uses `?` placeholders, so user text is always data, never SQL. It is tested with strings such as `' OR '1'='1`.
- *Why can't an admin delete audit entries?* There is no page for it, and the database triggers refuse it even if code tried.

---

## 10. Roles and access control (RBAC)

**What it does.** There are five roles, with exactly the permissions of Table 3.6:

| Role | Can do |
|---|---|
| Administrator | users and audit log only |
| Finance Manager | upload, train, add months, dashboard, performance, alerts, export |
| Budget Analyst | dashboard, performance, alerts, export |
| Head of Department | their **own** department only: dashboard, alerts, export |
| Management | dashboard and alerts |

**How it is enforced (on the server, never only by hiding menu items).**
- Every route carries `@requires("<permission>")` (`app/auth.py`). The `PERMISSIONS` dictionary *is* Table 3.6.
- **Deny by default.** Before every request, the app checks that the route has such a decorator. A route someone forgot to protect returns 403.
- **Scope checks** (`app/scope.py`) run on every data request: dataset IDs, series names, chart data, exports and alerts.
  - A Head of Department who changes `series=Pharmacy` to `series=Hospital total` or `Laboratory` in the address bar gets **403**.
  - So does one asking for a dataset that does not contain their department.

**Worked example.** The test `test_role_route_matrix` tries every one of the app's routes for each of the five roles. Each role reaches exactly what Table 3.6 allows, and gets 403 on everything else.

**Examiner questions.**
- *If the HOD types another department's URL, what happens?* 403, and no data is sent. Tested for the dashboard, chart JSON, CSV export, print view and alerts.
- *Why can't Management export?* Table 3.6 gives export only to the Finance Manager, the Budget Analyst and the Head of Department (own department). The design was followed exactly.

---

## 11. Upload → retrain flow (and adding new months)

**Upload (FR3–FR6)** (`app/routes/data.py`: `upload()`):
1. The file must be `.csv` and at most 10 MB.
2. It is saved under a **random name** in `instance/uploads/`, outside the web folder, and read with pandas only. It is never executed.
3. Validation runs (§1). If it fails, the error is shown with a template download.
4. If it succeeds, cleaning runs, the dataset is stored, and the cleaning report is shown.
5. The Finance Manager presses **Start training**. A background thread runs the pipeline (§3–§7), and the status page asks the server every 3 seconds how it is going.
6. Only a run that succeeds becomes active.

**Add new months (FR15, FR16)** (`db/training.py`: `add_new_months()`):
1. The new rows are validated, and checked against the dataset's departments.
2. Months that already exist are refused unless "replace" is ticked.
3. The new rows are cleaned using the existing history for the rolling median.
4. Each new actual (each department and the total) is compared with the forecast of the run that is **active before retraining**. If it lies outside the 80% range, an alert is created with: series, month, actual, forecast, range, % difference and direction.
5. Every alert is written to the audit log.
6. Retraining starts automatically.

**Worked example (TH01 trained to Dec 2024 with all five models, then the 2025 files added).**

| File | Comparisons | Alerts | Above | Below | Coverage |
|---|---|---|---|---|---|
| Normal 2025 months | 108 | 62 | 62 | 0 | 42.6% |
| Artificial shock file (all departments −35% in Mar–Apr 2025) | 108 | 66 | 50 | 16 | 38.9% |

- *Normal file:* the misses come from the January 2025 price jump (Limitation L1).
- *Shock file:* the 16 below-range alerts are the shocked months, including Pharmacy and the total in March and April.
- Example: in the normal file, the total for January 2025 was forecast at ₦145.9m (range ₦139.1m–₦153.1m), and the actual was ₦172.8m. That gives an "above" alert.

**Examiner questions.**
- *Why compare with the previous run and not retrain first?* The point is to check the forecast that managers were actually using when the month happened. After retraining, the model has already seen that month.
- *Does an alert mean the data is wrong?* No. An 80% range is expected to miss about 1 month in 5. The page says: "an alert means *check this*, not *this is an error*".

---

## 12. Security measures (each one is tested; see `tests/test_security.py`)

| Measure | What it protects against | Where |
|---|---|---|
| Passwords hashed with werkzeug (scrypt, salted); never stored, logged or shown | Stolen database revealing passwords | `app/auth.py`, `app/routes/admin.py` |
| Password policy: at least 8 characters, letters and numbers; change at first log-in | Weak or default passwords | `password_problem()`; `create_admin.py` prompts, with no default password |
| Lock-out: 5 failures in a row → 15 minutes; every failure logged; one message for every failure; equal timing for unknown users | Password guessing; finding out which usernames exist | `auth.login()`, `db.record_login_failure()` |
| Session cookie: HttpOnly, SameSite=Lax, Secure when HTTPS is on; 30-minute idle timeout; new session at log-in; log-out clears it; per-user session token | Cookie theft through scripts; cross-site requests; session fixation; replaying an old cookie | `app/__init__.py`, `auth.install()` |
| Random `SECRET_KEY` in `instance/secret_key` (git-ignored) | Forged session cookies | `_secret_key()` |
| Deactivated user logged out at their next request | A dismissed employee keeping access | `auth.install()` |
| `@requires` on every route; deny by default; scope checks on every ID and series | Reaching pages or data beyond one's role (including by URL tampering) | `app/auth.py`, `app/scope.py` |
| Only an admin manages users; the last active admin cannot be removed | Privilege escalation; locking everyone out | `app/routes/admin.py` |
| Parameterised SQL only | SQL injection | `db/database.py` |
| Jinja auto-escaping; no `\|safe`; chart JSON escaped like `tojson` | Cross-site scripting (XSS) through dataset or department names | templates, `dashboard.json_response()` |
| CSRF token on every form and POST (Flask-WTF) | A malicious site submitting forms as the user | `app/__init__.py` |
| Uploads: `.csv` only, ≤ 10 MB, `secure_filename`, random stored name outside `static/`, parsed by pandas only, row and column limits | Path traversal; running uploaded files; memory exhaustion | `data.save_and_read_upload()`, `cleaning.validate()` |
| Export cells starting with `= + - @` get a leading `'` | Formula (CSV) injection when opened in Excel | `dashboard.neutralise()` |
| Headers: Content-Security-Policy (self only, no inline scripts), nosniff, X-Frame-Options DENY, Referrer-Policy same-origin, `no-store` on pages | XSS, clickjacking, leaking URLs, cached financial data | `security_headers()` |
| Debug off; custom 403/404/413/500 pages without stack traces | Leaking code and file paths | `create_app()` |
| Binds to 127.0.0.1; HTTPS required for network use (README) | Exposure on the network | `run.py` |
| `instance/`, `data/private/`, `*.db`, the secret key git-ignored; no external services, no CDN (Chart.js served locally) | Data leaving the hospital (NFR8) | `.gitignore`, `app/static/js/chart.umd.min.js` |
| Audit log: log-ins, failures, lock-outs, uploads, training, alerts, exports, user changes, with user, time and IP; cannot be edited or deleted | Untraceable actions | `db.audit()`, triggers in `schema.sql` |
| `bandit` and `pip-audit` | Known insecure code patterns and vulnerable packages | `reports/security/` |
| Backup script (`scripts/backup_db.py`) | Data loss | README §5 |

**Examiner questions.**
- *Flask sessions are stored in a cookie. Can a stolen cookie be reused after log-out?* No. Each log-in stores a random token in the user's database row, and every request checks it. Log-out clears it, so an old cookie stops working (`test_logout_clears_session_and_old_cookie_is_useless`).
- *Why the same error message for a wrong username and a wrong password?* So an attacker cannot use the log-in page to find out which usernames exist.
- *How do you know you followed your own security rules?* Each rule has an automated test: 42 security test cases, plus the role × route matrix. The test results are in `reports/test_results.csv`.
