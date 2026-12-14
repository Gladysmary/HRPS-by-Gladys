"""Build reports/test_results.csv from a REAL pytest run.

    python scripts/make_test_results.py

Runs the whole test suite with JUnit XML output (reports/pytest_results.xml), then writes one
row per test case: Test ID, Requirement (FR/NFR/SEC), Description, Expected, Actual, Pass/Fail.
"Actual" is "As expected" for a passed test, or the first line of the failure message.
SEC = a security requirement of the build specification (supports NFR1 and NFR8).
"""

import csv
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

HRPS = Path(__file__).resolve().parents[1]
XML = HRPS / "reports" / "pytest_results.xml"
OUT = HRPS / "reports" / "test_results.csv"

# test function -> (requirement, description, expected result)
MAP = {
    # Phase 1: demo upload files
    "test_hospital_uploads_match_clean_data": ("FR3", "Demo upload files for TH01/FMC01/PVT01 are in the template format", "120 months, totals equal the clean starter data"),
    "test_raw_upload_keeps_planted_problems": ("FR5", "TH01_raw upload keeps the planted problems", "Missing values and duplicate rows present"),
    "test_split_files_add_up_to_full_upload": ("FR15", "Files to Dec 2024 + 2025 months equal the full TH01 file", "Row counts and totals add up"),
    "test_shock_file_cuts_pharmacy_and_total_by_35_percent": ("FR16", "Artificial shock file", "Pharmacy and total x0.65 in Mar-Apr 2025, other months unchanged"),
    "test_demo_hospital_has_five_new_departments": ("FR3", "Made-up hospital file", "5 new department names, 48 months, positive revenue"),
    "test_maryland_upload": ("FR3", "Maryland MD-H09 upload file", "9 departments, Jul 2016 - Jun 2026"),
    "test_bad_files_have_their_defect": ("FR4", "Bad test files contain exactly their defect", "Missing column / 3 bad dates / 3 text revenues / 24 months"),
    # Phase 2: validation and cleaning
    "test_bad_files_are_rejected_with_clear_message": ("FR4", "Invalid uploads are rejected", "Rejected with a clear message naming the problem"),
    "test_good_files_pass_validation": ("FR4", "Valid uploads pass validation", "Accepted"),
    "test_column_aliases_are_accepted": ("FR4", "Column-name aliases (Month, dept, revenue_ngn)", "Mapped to date, department, revenue"),
    "test_too_many_columns_rejected": ("SEC", "File with too many columns", "Rejected"),
    "test_reserved_total_name_rejected": ("FR4", "Department named like the hospital total", "Rejected"),
    "test_cleaning_acceptance_TH01_raw": ("FR5", "Cleaning acceptance test on TH01_raw", "All 4 planted TH01 errors found, no false positives; duplicates removed; gaps filled"),
    "test_cleaning_finds_all_six_planted_outliers_in_full_raw_file": ("FR5", "Cleaning on the full raw file (3 hospitals)", "All 6 planted errors found, no false positives"),
    "test_genuine_shocks_survive_cleaning": ("FR5", "Genuine shocks (COVID 2020, strike 2021, 2023) are kept", "Not flagged; cleaned totals within 3% of true values"),
    "test_zero_and_negative_values_are_errors": ("FR5", "Zero and negative revenue", "Treated as errors and replaced"),
    "test_missing_month_is_inserted_and_filled": ("FR5", "A missing month", "Inserted and filled for every department"),
    # Phase 2: forecasting
    "test_forecast_shape_and_positivity": ("FR8", "Final forecasts for TH01 (all five models)", "12 months x every series, positive, no missing values"),
    "test_reconciled_forecasts_are_coherent": ("FR8", "Coherence of reconciled forecasts", "Departments sum to the total within 0.01%"),
    "test_ranges_contain_point_forecast": ("FR8", "80% forecast ranges", "lower < forecast < upper for every month and series"),
    "test_backtest_selection_and_baseline_comparison": ("FR7, NFR5", "Backtesting and model selection", "3 origins, 5 models, lowest MASE chosen, baseline comparison reported"),
    "test_training_time_under_5_minutes": ("NFR2", "Full training time, TH01 (120 months x 9 series)", "Under 300 seconds"),
    "test_reconciliation_methods_on_small_example": ("FR8", "Bottom-up, OLS and WLS on a hand-worked example", "Coherent; values equal the hand calculation"),
    "test_backtest_origins": ("FR7", "Rolling origins for 120, 48 and 36 months", "Last test month = last data month; >= 24 training months"),
    "test_temporal_sums_and_projection": ("FR9", "Quarterly/annual views with partly past periods", "Sums correct; labelled projection / incomplete"),
    "test_temporal_views_of_real_run_add_up": ("FR9", "Temporal views of the TH01 forecasts", "Quarterly and annual totals equal the monthly total"),
    "test_five_department_made_up_hospital_trains": ("FR7, FR8", "Any hospital: made-up 5-department hospital", "Trains and forecasts all 6 series"),
    "test_macro_features_dropped_for_usd_and_carried_forward_past_end": ("FR7", "Exogenous features for USD data and for months past the macro files", "Dropped for USD; last value carried forward with a warning"),
    "test_append_new_months": ("FR15", "Append the 2025 months (engine)", "120 months afterwards; totals equal the full file"),
    "test_append_rejects_existing_months_unless_confirmed": ("FR15", "Months that already exist", "Rejected unless replacing is confirmed"),
    "test_append_rejects_unknown_department": ("FR15", "New months with an unknown department", "Rejected"),
    "test_append_detects_outlier_in_new_rows": ("FR15", "Outlier in new months (checked against history)", "Detected and replaced"),
    "test_normal_file_alerts_are_the_january_2025_price_step": ("FR16", "Normal 2025 months vs forecasts made in Dec 2024 (engine)", "All alerts above the range, starting Jan 2025 (see Limitation L1)"),
    # Phase 3: database
    "test_seven_tables": ("FR6", "Database schema", "Exactly the seven tables of Table 3.8"),
    "test_password_stored_as_salted_hash": ("NFR1", "Password storage", "Salted hash; plain password nowhere in the database"),
    "test_head_of_department_needs_department": ("FR2", "Head of Department without a department", "Rejected by the database"),
    "test_usernames_unique_case_insensitive": ("FR2", "Duplicate username (different case)", "Rejected"),
    "test_sql_injection_string_is_just_data": ("SEC", "SQL-injection text in a database lookup", "Treated as plain text; no match"),
    "test_dataset_round_trip": ("FR6", "Store and read back a dataset", "Records, currency and cleaning report stored unchanged"),
    "test_revenue_records_primary_key_and_positive": ("FR6", "revenue_records keys and checks", "Duplicate key and revenue <= 0 rejected"),
    "test_successful_run_becomes_active": ("FR8, NFR4", "Successful training run", "Becomes the active run with metrics and forecasts"),
    "test_failed_run_keeps_previous_active_run": ("NFR4", "Training run that fails", "Marked failed with a message; previous forecasts stay active"),
    "test_failure_while_saving_rolls_back": ("NFR4", "Failure while saving results", "Nothing saved; previous run stays active"),
    "test_only_one_active_run_and_only_if_succeeded": ("NFR4", "Active-run rules in the database", "Only one active run; only a succeeded run can be active"),
    "test_audit_log_cannot_be_changed_or_deleted": ("FR13", "Editing or deleting audit entries", "Refused by the database"),
    "test_add_new_months_stores_rows_alerts_and_queues_run": ("FR15, FR16", "Add new months (database level)", "Rows stored, alerts stored and logged, retraining queued, duplicates rejected"),
    # Phase 4: web
    "test_route_list_covers_every_endpoint": ("NFR1", "Role x route matrix covers every route", "No route missing from the matrix"),
    "test_every_route_has_a_role_decorator": ("NFR1", "Every route declares its roles", "All routes decorated"),
    "test_route_without_decorator_is_denied": ("NFR1", "Deny by default", "A route without a decorator returns 403"),
    "test_role_route_matrix": ("NFR1", "Role x route permissions (Table 3.6)", "Allowed routes reachable; all others 403"),
    "test_logged_out_user_is_sent_to_login": ("FR1", "Pages without logging in", "Redirected to the log-in page"),
    "test_hod_url_tampering_gets_403": ("FR10, SEC", "Head of Department changing URL/query parameters", "403, no other department's data"),
    "test_hod_sees_only_own_department": ("FR10", "Head of Department dashboard, chart data and export", "Only their own department"),
    "test_hod_sees_only_own_alerts": ("FR16", "Head of Department alerts page", "Only their own department's alerts"),
    "test_hod_for_laboratory_sees_only_laboratory": ("FR10", "Head of Department of another department", "Only Laboratory; Pharmacy refused"),
    "test_dashboard_parts": ("FR9", "Dashboard (monthly/quarterly/annual)", "Cards, chart, share chart, table, currency sign, alert months"),
    "test_management_dashboard_has_no_export": ("FR12", "Management dashboard", "Dashboard shown without export (Table 3.6)"),
    "test_alert_links_to_marked_chart": ("FR16", "Alert link to the dashboard", "Dashboard opens with the alert month marked"),
    "test_alert_badge_in_menu": ("FR16", "Alert count badge in the menu", "Correct count, scoped to the user"),
    "test_performance_page": ("FR11, NFR5", "Model performance page", "Metrics, chosen model, baseline and reconciliation comparison"),
    "test_export_and_print": ("FR12", "CSV export and print view", "All series exported; ranges consistent; print page shown"),
    "test_upload_validation_errors_show_message_and_template": ("FR4", "Bad uploads through the web page", "Clear message and template link"),
    "test_upload_success_shows_cleaning_report": ("FR5, FR6", "Upload of TH01_raw through the web page", "Cleaning report shown; dataset stored; file stored under a random name"),
    "test_template_download": ("FR4", "Template download", "CSV with the template columns"),
    "test_train_from_web_makes_run_active": ("FR7, FR8", "Train from the web page", "Run succeeds and becomes active"),
    "test_failed_run_from_web_keeps_old_active_run": ("NFR4", "Failed training through the web", "Failure message shown; old forecasts unchanged"),
    "test_append_2025_months_through_web": ("FR15", "Add the 2025 months through the web", "Months added, cleaning report shown, retrained automatically"),
    "test_duplicate_months_rejected_unless_confirmed": ("FR15", "Adding the same months again through the web", "Rejected unless 'replace' is ticked"),
    "test_normal_file_alerts_are_upward_price_step": ("FR16", "Normal 2025 months through the web", "All alerts above the range (Limitation L1)"),
    "test_hod_sees_only_own_department_alerts_after_append": ("FR16", "Head of Department alerts after new months", "Only Pharmacy alerts"),
    # security
    "test_no_plain_text_passwords_in_database": ("NFR1, SEC", "Passwords in the database", "Only scrypt/pbkdf2 hashes; no plain text"),
    "test_same_error_for_unknown_user_and_wrong_password": ("SEC", "Log-in error messages", "Same message for unknown user and wrong password"),
    "test_lockout_after_five_failures": ("SEC", "5 failed log-ins in a row", "Account locked 15 minutes; failures and lock-out logged"),
    "test_failed_and_successful_logins_are_audited_with_ip": ("FR13", "Audit of log-ins", "Success and failure logged with time and IP"),
    "test_sql_injection_in_login": ("SEC", "SQL-injection strings in the log-in form", "Log-in refused; tables intact"),
    "test_sql_injection_in_forms_is_stored_as_text": ("SEC", "SQL-injection string as dataset name / in a URL", "Stored as text; bad id gives 404"),
    "test_password_policy_and_first_login_change": ("FR14, SEC", "Password policy and first log-in", "Must change password; weak passwords refused"),
    "test_session_cookie_flags_and_regeneration": ("SEC", "Session cookie", "HttpOnly, SameSite=Lax, Secure with HTTPS; regenerated at log-in"),
    "test_session_times_out_after_30_minutes": ("FR1", "30 minutes without activity", "Logged out"),
    "test_logout_clears_session_and_old_cookie_is_useless": ("FR1, SEC", "Log-out", "Session cleared; replayed old cookie refused"),
    "test_every_role_can_log_out": ("FR1", "Log-out for every role", "Logged out"),
    "test_deactivated_user_logged_out_at_next_request": ("FR2, SEC", "User deactivated while logged in", "Logged out at the next request; cannot log in"),
    "test_last_active_admin_cannot_be_deactivated_or_demoted": ("FR2, SEC", "Deactivating/demoting the last administrator", "Refused"),
    "test_only_admin_creates_users_and_changes_roles": ("FR2, NFR1", "Non-admins creating users", "403; no user created"),
    "test_user_changes_are_audited": ("FR13", "User creation and role change", "Logged in the audit log"),
    "test_secret_key_is_random_and_stored_in_instance": ("SEC", "SECRET_KEY", "Random per installation, stored in git-ignored instance/"),
    "test_csrf_missing_is_rejected": ("SEC", "POST without or with a forged CSRF token", "Rejected (400); nothing changed"),
    "test_every_form_has_a_csrf_token": ("SEC", "CSRF token in every form", "Every POST form has a token"),
    "test_xss_in_dataset_and_department_names_is_escaped": ("SEC", "XSS payload in dataset and department names", "Rendered escaped on every page and in JSON"),
    "test_oversized_upload_rejected": ("SEC", "Upload over 10 MB", "Rejected with 413 page"),
    "test_non_csv_upload_rejected": ("SEC", "Non-CSV upload", "Rejected"),
    "test_path_traversal_filename_is_sanitised": ("SEC", "File name with ../", "Sanitised; stored under a random name"),
    "test_formula_injection_is_neutralised_in_export": ("SEC", "Formula injection in export", "Cells starting = + - @ prefixed with '"),
    "test_security_headers_present": ("SEC", "Security headers", "CSP, nosniff, DENY, same-origin, no-store present"),
    "test_csp_has_no_unsafe_inline_and_templates_have_no_inline_script": ("SEC", "No inline scripts/styles; no |safe", "None found; CSP without unsafe-inline"),
    "test_no_external_resources": ("NFR6, NFR8", "Works offline", "No external URLs; Chart.js served locally"),
    "test_error_pages_show_no_stack_trace": ("SEC", "500 and 404 pages", "Friendly page; no stack trace or file path; debug off"),
    "test_server_binds_to_localhost_by_default": ("SEC, NFR8", "Default server address", "127.0.0.1, debug off"),
    "test_audit_log_has_no_edit_or_delete_route": ("FR13", "Audit log in the app", "Read-only page; no edit/delete route"),
    "test_backup_script": ("SEC", "Database backup script", "Dated copy that can be opened"),
}
# same function name in two files
MAP_BY_FILE = {
    ("test_engine", "test_shock_file_raises_alerts_for_pharmacy_and_total"):
        ("FR16", "Shock file vs forecasts made in Dec 2024 (engine)", "Alerts below the range for Pharmacy and total, Mar-Apr 2025"),
    ("test_web", "test_shock_file_raises_alerts_for_pharmacy_and_total"):
        ("FR16", "Shock file through the web", "Alerts for Pharmacy and total, Mar-Apr 2025; shown and logged"),
}


def main():
    if "--no-run" not in sys.argv:
        subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:warnings", "tests", f"--junitxml={XML}"],
                       cwd=HRPS)
    root = ET.parse(XML).getroot()
    rows, counts = [], Counter()
    for case in root.iter("testcase"):
        module = case.get("classname").split(".")[-1]
        name = case.get("name")
        func, _, param = name.partition("[")
        key = MAP_BY_FILE.get((module, func)) or MAP.get(func)
        if key is None:
            raise SystemExit(f"No requirement mapping for {module}::{func}; add it to MAP.")
        req, desc, expected = key
        failure = case.find("failure")
        if failure is None:
            failure = case.find("error")
        skipped = case.find("skipped")
        status = "Fail" if failure is not None else ("Skipped" if skipped is not None else "Pass")
        actual = "As expected" if status == "Pass" else (
            (failure.get("message") or "").splitlines()[0][:200] if failure is not None else "Skipped")
        if param:
            desc = f"{desc} [{param.rstrip(']')}]"
        counts[status] += 1
        rows.append({"Test ID": f"T{len(rows) + 1:03d}", "Requirement": req, "Description": desc,
                     "Expected": expected, "Actual": actual, "Pass/Fail": status,
                     "Test function": f"{module}::{name}", "Time (s)": round(float(case.get("time", 0)), 2)})
    with OUT.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} test cases written to {OUT}: {dict(counts)}")


if __name__ == "__main__":
    main()
