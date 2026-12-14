"""Authentication, sessions and role-based access control (FR1, FR2, FR14, NFR1).

PERMISSIONS is Table 3.6 of the report. Every route is decorated with @requires(<permission>);
install() adds a before_request check that DENIES any route without a decorator
(deny by default), so a forgotten decorator can never expose data.
"""

import re
import secrets
from datetime import datetime, timezone
from functools import wraps

import pandas as pd
from flask import (Blueprint, abort, current_app, flash, g, redirect, render_template, request, session,
                   url_for)
from werkzeug.security import check_password_hash, generate_password_hash

from db import database as db

bp = Blueprint("auth", __name__)

ALL = ("admin", "finance_manager", "budget_analyst", "head_of_department", "management")
# Table 3.6: actors and their permissions
PERMISSIONS = {
    "account":          ALL,                                                        # log in/out, change password
    "manage_users":     ("admin",),
    "view_audit":       ("admin",),
    "upload":           ("finance_manager",),
    "train":            ("finance_manager",),
    "add_months":       ("finance_manager",),
    "view_alerts":      ("finance_manager", "budget_analyst", "head_of_department", "management"),
    "view_performance": ("finance_manager", "budget_analyst"),
    "view_dashboard":   ("finance_manager", "budget_analyst", "management", "head_of_department"),  # HOD: own dept
    "export":           ("finance_manager", "budget_analyst", "head_of_department"),               # HOD: own dept
}
PUBLIC_ENDPOINTS = {"static", "auth.login"}
# Pages a user who must change their password may still open
PASSWORD_CHANGE_ENDPOINTS = {"auth.change_password", "auth.logout", "static"}

# Dummy hash so a wrong username takes as long as a wrong password (no username probing by timing)
_DUMMY_HASH = generate_password_hash("not-a-real-password-0")
LOGIN_ERROR = "Incorrect username or password."


def get_db():
    if "db" not in g:
        g.db = db.connect(current_app.config["DATABASE"])
    return g.db


def requires(permission):
    """Route decorator: only roles listed in PERMISSIONS[permission] may call the route."""
    roles = PERMISSIONS[permission]

    def deco(view):
        @wraps(view)
        def wrapper(*args, **kwargs):
            user = g.get("user")
            if user is None:
                return redirect(url_for("auth.login", next=request.full_path))
            if user["role"] not in roles:
                abort(403)
            return view(*args, **kwargs)
        wrapper.required_roles = roles
        wrapper.permission = permission
        return wrapper
    return deco


def can(permission, user=None):
    user = user if user is not None else g.get("user")
    return user is not None and user["role"] in PERMISSIONS[permission]


def password_problem(pw):
    """Password policy: at least 8 characters, with letters and numbers. Returns a message or None."""
    if len(pw) < 8:
        return "The password must have at least 8 characters."
    if not re.search(r"[A-Za-z]", pw) or not re.search(r"[0-9]", pw):
        return "The password must contain both letters and numbers."
    return None


def client_ip():
    return request.remote_addr


def install(app):
    @app.before_request
    def load_user_and_check():
        g.user = None
        endpoint = request.endpoint
        view = app.view_functions.get(endpoint)
        # deny by default: any non-public route must have a @requires decorator
        if endpoint not in PUBLIC_ENDPOINTS and view is not None and not hasattr(view, "required_roles"):
            abort(403)
        uid = session.get("uid")
        if uid is None:
            return None
        conn = get_db()
        user = db.get_user(conn, uid)
        # session must match the user's current log-in token; deactivated users are logged out
        if user is None or not user["is_active"] or not user["session_token"] \
                or not secrets.compare_digest(user["session_token"], session.get("token", "")):
            session.clear()
            if user is not None and not user["is_active"]:
                flash("Your account has been deactivated.", "error")
            return redirect(url_for("auth.login")) if endpoint not in PUBLIC_ENDPOINTS else None
        # idle timeout (FR1)
        last = session.get("last_seen", 0)
        now = datetime.now(timezone.utc).timestamp()
        if now - last > app.config["IDLE_TIMEOUT_MINUTES"] * 60:
            db.clear_session_token(conn, uid)
            db.audit(conn, "session_timeout", user_id=uid, username=user["username"], ip=client_ip())
            session.clear()
            flash("You were logged out after 30 minutes without activity.", "info")
            return redirect(url_for("auth.login"))
        session["last_seen"] = now
        g.user = user
        if user["must_change_password"] and endpoint not in PASSWORD_CHANGE_ENDPOINTS:
            flash("Please choose a new password before you continue.", "info")
            return redirect(url_for("auth.change_password"))
        return None

    @app.context_processor
    def inject():
        return {"current_user": g.get("user"), "can": can, "role_label": db.ROLE_LABELS}


def home_for(user):
    if user["role"] == "admin":
        return url_for("admin.users")
    return url_for("dashboard.dashboard")


@bp.route("/login", methods=["GET", "POST"])
def login():
    if g.get("user"):
        return redirect(home_for(g.user))
    if request.method == "POST":
        conn = get_db()
        username = request.form.get("username", "").strip()[:80]
        password = request.form.get("password", "")
        user = db.get_user_by_username(conn, username) if username else None
        cfg = current_app.config
        if user is None:
            check_password_hash(_DUMMY_HASH, password)        # same work as a real check
            db.audit(conn, "login_failed", username=username, details="unknown username", ip=client_ip())
            flash(LOGIN_ERROR, "error")
            return render_template("login.html"), 401
        locked = user["locked_until"] and pd.Timestamp(user["locked_until"]) > pd.Timestamp.now(tz="UTC")
        if locked or not user["is_active"] or not check_password_hash(user["password_hash"], password):
            reason = "account locked" if locked else ("account deactivated" if not user["is_active"] else "wrong password")
            db.audit(conn, "login_failed", user_id=user["id"], username=username, details=reason, ip=client_ip())
            if not locked and user["is_active"] and db.record_login_failure(
                    conn, user["id"], cfg["MAX_FAILED_LOGINS"], cfg["LOCK_MINUTES"]):
                db.audit(conn, "account_locked", user_id=user["id"], username=username, ip=client_ip(),
                         details=f"{cfg['MAX_FAILED_LOGINS']} failed log-ins in a row; locked for {cfg['LOCK_MINUTES']} minutes")
            flash(LOGIN_ERROR, "error")                        # same message in every case
            return render_template("login.html"), 401
        # success: regenerate the session (new token, old contents dropped)
        session.clear()
        token = secrets.token_urlsafe(32)
        db.record_login_success(conn, user["id"], token)
        session.permanent = True
        session["uid"] = user["id"]
        session["token"] = token
        session["last_seen"] = datetime.now(timezone.utc).timestamp()
        db.audit(conn, "login_success", user_id=user["id"], username=user["username"], ip=client_ip())
        return redirect(home_for(user))
    return render_template("login.html")


@bp.route("/logout", methods=["POST"])
@requires("account")
def logout():
    conn = get_db()
    db.clear_session_token(conn, g.user["id"])
    db.audit(conn, "logout", user_id=g.user["id"], username=g.user["username"], ip=client_ip())
    session.clear()
    flash("You have logged out.", "info")
    return redirect(url_for("auth.login"))


@bp.route("/")
@requires("account")
def index():
    return redirect(home_for(g.user))


@bp.route("/account/password", methods=["GET", "POST"])
@requires("account")
def change_password():
    if request.method == "POST":
        conn = get_db()
        current = request.form.get("current_password", "")
        new = request.form.get("new_password", "")
        confirm = request.form.get("confirm_password", "")
        error = None
        if not check_password_hash(g.user["password_hash"], current):
            error = "Your current password is not correct."
        elif new != confirm:
            error = "The two new passwords do not match."
        elif new == current:
            error = "The new password must be different from the current one."
        else:
            error = password_problem(new)
        if error:
            flash(error, "error")
            return render_template("change_password.html"), 400
        db.set_password(conn, g.user["id"], generate_password_hash(new), must_change_password=False)
        db.audit(conn, "password_changed", user_id=g.user["id"], username=g.user["username"], ip=client_ip())
        flash("Your password has been changed.", "success")
        return redirect(home_for(g.user))
    return render_template("change_password.html")
