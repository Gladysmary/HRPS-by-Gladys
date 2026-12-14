-- Database of the Hospital Revenue Prediction System (Table 3.8, Figure 3.8).
-- Seven tables. SQLite, accessed with Python's built-in sqlite3 module and
-- parameterised queries only.

PRAGMA foreign_keys = ON;

-- System users. Passwords are stored only as salted werkzeug hashes.
CREATE TABLE IF NOT EXISTS users (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    username             TEXT    NOT NULL UNIQUE COLLATE NOCASE,
    full_name            TEXT    NOT NULL,
    password_hash        TEXT    NOT NULL,
    role                 TEXT    NOT NULL CHECK (role IN
                         ('admin', 'finance_manager', 'budget_analyst', 'head_of_department', 'management')),
    department           TEXT,                      -- only for heads of department
    is_active            INTEGER NOT NULL DEFAULT 1,
    must_change_password INTEGER NOT NULL DEFAULT 1,  -- new users change password at first log-in
    failed_logins        INTEGER NOT NULL DEFAULT 0,  -- failed log-ins in a row
    locked_until         TEXT,                      -- ISO time; NULL = not locked
    session_token        TEXT,                      -- random token of the current log-in; NULL = logged out
    created_at           TEXT    NOT NULL,
    last_login_at        TEXT,
    CHECK (role <> 'head_of_department' OR department IS NOT NULL)
);

-- Each uploaded and cleaned dataset.
CREATE TABLE IF NOT EXISTS datasets (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    name                 TEXT    NOT NULL,
    currency             TEXT    NOT NULL CHECK (currency IN ('NGN', 'USD')),
    uploaded_by          INTEGER NOT NULL REFERENCES users(id),
    uploaded_at          TEXT    NOT NULL,
    original_filename    TEXT,                      -- sanitised name, for display only
    stored_file          TEXT,                      -- random file name inside instance/uploads
    first_month          TEXT    NOT NULL,          -- YYYY-MM-01
    last_month           TEXT    NOT NULL,
    n_months             INTEGER NOT NULL,
    departments_json     TEXT    NOT NULL,          -- JSON list of department names
    cleaning_report_json TEXT    NOT NULL           -- JSON cleaning report of the upload (FR5, FR6)
);

-- Cleaned monthly revenue by department.
CREATE TABLE IF NOT EXISTS revenue_records (
    dataset_id           INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    month                TEXT    NOT NULL,          -- YYYY-MM-01
    department           TEXT    NOT NULL,
    revenue              REAL    NOT NULL CHECK (revenue > 0),
    PRIMARY KEY (dataset_id, month, department)
);

-- Each training run. A run becomes active only after it succeeds (NFR4).
CREATE TABLE IF NOT EXISTS model_runs (
    id                     INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id             INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    run_by                 INTEGER NOT NULL REFERENCES users(id),
    trigger                TEXT    NOT NULL CHECK (trigger IN ('upload', 'new_months', 'manual')),
    status                 TEXT    NOT NULL CHECK (status IN ('queued', 'running', 'succeeded', 'failed')),
    queued_at              TEXT    NOT NULL,
    started_at             TEXT,
    finished_at            TEXT,
    duration_s             REAL,
    reconciliation_method  TEXT,
    chosen_models_json     TEXT,                    -- {series: model}
    selection_json         TEXT,                    -- per series: MASE, baseline MASE, beats baseline (NFR5)
    reconciliation_json    TEXT,                    -- backtest comparison of Base/Bottom-up/OLS/WLS
    warnings_json          TEXT,
    error_message          TEXT,                    -- shown when status = failed
    data_last_month        TEXT,                    -- last month of data the run was trained on
    n_origins              INTEGER,
    new_months_report_json TEXT,                    -- cleaning report of appended months (FR15)
    alerts_json            TEXT,                    -- alerts against the previous active run (FR16)
    is_active              INTEGER NOT NULL DEFAULT 0,
    CHECK (is_active = 0 OR status = 'succeeded')
);
-- At most one active run per dataset.
CREATE UNIQUE INDEX IF NOT EXISTS one_active_run ON model_runs(dataset_id) WHERE is_active = 1;

-- Accuracy of every model for every series in a run (FR7, FR11).
CREATE TABLE IF NOT EXISTS model_metrics (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id               INTEGER NOT NULL REFERENCES model_runs(id) ON DELETE CASCADE,
    model                TEXT    NOT NULL,
    series               TEXT    NOT NULL,
    mae                  REAL,
    rmse                 REAL,
    mape                 REAL,
    mase                 REAL,
    is_selected          INTEGER NOT NULL DEFAULT 0,
    UNIQUE (run_id, model, series)
);

-- Reconciled forecasts with 80% ranges (FR8).
CREATE TABLE IF NOT EXISTS forecasts (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id               INTEGER NOT NULL REFERENCES model_runs(id) ON DELETE CASCADE,
    month                TEXT    NOT NULL,
    series               TEXT    NOT NULL,
    h                    INTEGER NOT NULL,
    forecast             REAL    NOT NULL,
    lower                REAL    NOT NULL,
    upper                REAL    NOT NULL,
    base_forecast        REAL,
    model                TEXT,
    UNIQUE (run_id, month, series)
);

-- Record of actions (FR13). Entries cannot be changed or deleted (triggers below).
CREATE TABLE IF NOT EXISTS audit_log (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    time                 TEXT    NOT NULL,
    user_id              INTEGER REFERENCES users(id),
    username             TEXT,                      -- as typed, also for failed log-ins
    action               TEXT    NOT NULL,
    details              TEXT,
    ip                   TEXT
);
CREATE TRIGGER IF NOT EXISTS audit_log_no_update BEFORE UPDATE ON audit_log
BEGIN SELECT RAISE(ABORT, 'audit log entries cannot be changed'); END;
CREATE TRIGGER IF NOT EXISTS audit_log_no_delete BEFORE DELETE ON audit_log
BEGIN SELECT RAISE(ABORT, 'audit log entries cannot be deleted'); END;
