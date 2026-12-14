"""Flask web application (presentation + application tier).

create_app() builds the app:
  - SECRET_KEY: random, generated on first run, stored in instance/secret_key (git-ignored)
  - session cookies: HttpOnly, SameSite=Lax, Secure when HTTPS is on; 30-minute idle timeout
  - CSRF protection on every POST (Flask-WTF)
  - uploads limited to 10 MB
  - security headers on every response; custom error pages without stack traces
  - deny by default: every route must declare its allowed roles (see auth.requires)
"""

import os
import secrets
from datetime import timedelta
from pathlib import Path

from flask import Flask, g, render_template, request
from flask_wtf.csrf import CSRFError, CSRFProtect

from db import database as db

HRPS_DIR = Path(__file__).resolve().parents[1]
csrf = CSRFProtect()


def _secret_key(instance):
    """Read the secret key, or create a random one on first run. Never hard-coded."""
    path = Path(instance) / "secret_key"
    if not path.exists():
        path.write_text(secrets.token_hex(32), encoding="ascii")
    return path.read_text(encoding="ascii").strip()


def create_app(config=None):
    instance = Path((config or {}).get("INSTANCE_PATH", HRPS_DIR / "instance"))
    instance.mkdir(parents=True, exist_ok=True)
    (instance / "uploads").mkdir(exist_ok=True)
    app = Flask(__name__, instance_path=str(instance), instance_relative_config=True)
    https = os.environ.get("HRPS_HTTPS", "0") == "1"
    app.config.update(
        SECRET_KEY=_secret_key(instance),
        DATABASE=str(instance / "hrps.db"),
        UPLOAD_FOLDER=str(instance / "uploads"),          # outside the static folder
        MAX_CONTENT_LENGTH=10 * 1024 * 1024,               # 10 MB
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=https,
        SESSION_COOKIE_NAME="hrps_session",
        PERMANENT_SESSION_LIFETIME=timedelta(minutes=30),
        IDLE_TIMEOUT_MINUTES=30,
        MAX_FAILED_LOGINS=5,
        LOCK_MINUTES=15,
        WTF_CSRF_TIME_LIMIT=None,                          # token lives as long as the session
        TRAIN_IN_BACKGROUND=True,                          # tests run training synchronously
        PIPELINE_KWARGS={},                                # tests may pass a faster model set
        DEBUG=False,
    )
    if config:
        app.config.update(config)

    csrf.init_app(app)
    conn = db.connect(app.config["DATABASE"])
    db.init_db(conn)
    conn.close()

    from app import auth, formatting
    from app.routes import admin, alerts, dashboard, data, performance
    for bp in (auth.bp, admin.bp, data.bp, dashboard.bp, performance.bp, alerts.bp):
        app.register_blueprint(bp)
    formatting.register(app)
    auth.install(app)                    # session checks + deny-by-default before every request

    @app.teardown_appcontext
    def close_db(exc):
        c = g.pop("db", None)
        if c is not None:
            c.close()

    @app.after_request
    def security_headers(resp):
        resp.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
            "object-src 'none'; base-uri 'self'; form-action 'self'; frame-ancestors 'none'")
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["Referrer-Policy"] = "same-origin"
        if request.endpoint != "static":
            resp.headers["Cache-Control"] = "no-store"
        return resp

    def error_page(code, title, message):
        return render_template("error.html", code=code, title=title, message=message), code

    app.register_error_handler(403, lambda e: error_page(403, "Access denied",
                               "You do not have permission to view this page or data."))
    app.register_error_handler(404, lambda e: error_page(404, "Page not found", "This page does not exist."))
    app.register_error_handler(413, lambda e: error_page(413, "File too large",
                               "The file is larger than 10 MB. Please upload a smaller CSV file."))
    app.register_error_handler(500, lambda e: error_page(500, "Something went wrong",
                               "The server could not complete the request. Please try again or contact the administrator."))
    app.register_error_handler(CSRFError, lambda e: error_page(400, "Form expired",
                               "The form was missing its security token or it had expired. Go back, reload the page and try again."))
    return app
