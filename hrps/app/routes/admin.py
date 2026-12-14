"""Administrator pages: users (FR2) and audit log (FR13)."""

import re
import sqlite3

from flask import Blueprint, abort, flash, g, redirect, render_template, request, url_for
from werkzeug.security import generate_password_hash

from app.auth import client_ip, get_db, password_problem, requires
from db import database as db

bp = Blueprint("admin", __name__, url_prefix="/admin")
USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,40}$")


def known_departments():
    names = set()
    for row in db.list_datasets(get_db()):
        names.update(db.dataset_departments(row))
    return sorted(names)


def read_user_form(creating):
    f = request.form
    data = {"full_name": f.get("full_name", "").strip()[:100], "username": f.get("username", "").strip(),
            "role": f.get("role", ""), "department": f.get("department", "").strip()[:100] or None,
            "is_active": f.get("is_active") == "on" if not creating else True,
            "password": f.get("password", "")}
    errors = []
    if not data["full_name"]:
        errors.append("Enter the full name.")
    if creating and not USERNAME_RE.match(data["username"]):
        errors.append("The username must be 3-40 letters, numbers, dots, dashes or underscores.")
    if data["role"] not in db.ROLES:
        errors.append("Choose a role.")
    if data["role"] == "head_of_department" and not data["department"]:
        errors.append("A Head of Department must be given a department.")
    if creating or data["password"]:
        problem = password_problem(data["password"])
        if problem:
            errors.append(problem)
    return data, errors


@bp.route("/users")
@requires("manage_users")
def users():
    return render_template("users.html", users=db.list_users(get_db()))


@bp.route("/users/new", methods=["GET", "POST"])
@requires("manage_users")
def new_user():
    if request.method == "POST":
        data, errors = read_user_form(creating=True)
        conn = get_db()
        if not errors:
            try:
                uid = db.create_user(conn, data["username"], data["full_name"],
                                     generate_password_hash(data["password"]), data["role"], data["department"],
                                     must_change_password=True)
            except sqlite3.IntegrityError:
                errors.append("That username is already taken.")
        if errors:
            for e in errors:
                flash(e, "error")
            return render_template("user_form.html", user=None, form=data, departments=known_departments()), 400
        db.audit(conn, "user_created", user_id=g.user["id"], username=g.user["username"], ip=client_ip(),
                 details=f"created user {data['username']} (id {uid}) as {data['role']}"
                         + (f", department {data['department']}" if data["role"] == "head_of_department" else ""))
        flash(f"User {data['username']} created. They must change the password at first log-in.", "success")
        return redirect(url_for("admin.users"))
    return render_template("user_form.html", user=None, form={}, departments=known_departments())


@bp.route("/users/<int:user_id>", methods=["GET", "POST"])
@requires("manage_users")
def edit_user(user_id):
    conn = get_db()
    user = db.get_user(conn, user_id)
    if user is None:
        abort(404)
    if request.method == "POST":
        data, errors = read_user_form(creating=False)
        # never remove the last active administrator
        losing_admin = user["role"] == "admin" and user["is_active"] and (
            data["role"] != "admin" or not data["is_active"])
        if losing_admin and db.count_active_admins(conn) <= 1:
            errors.append("This is the last active administrator; it cannot be deactivated or given another role.")
        if errors:
            for e in errors:
                flash(e, "error")
            return render_template("user_form.html", user=user, form=data, departments=known_departments()), 400
        db.update_user(conn, user_id, data["full_name"], data["role"], data["department"], data["is_active"])
        changes = []
        if data["role"] != user["role"]:
            changes.append(f"role {user['role']} -> {data['role']}")
        if (data["department"] or None) != user["department"] and data["role"] == "head_of_department":
            changes.append(f"department -> {data['department']}")
        if bool(data["is_active"]) != bool(user["is_active"]):
            changes.append("activated" if data["is_active"] else "deactivated")
        if data["password"]:
            db.set_password(conn, user_id, generate_password_hash(data["password"]), must_change_password=True)
            changes.append("password reset")
        if not data["is_active"]:
            db.clear_session_token(conn, user_id)           # logged out at the next request
        db.audit(conn, "user_updated", user_id=g.user["id"], username=g.user["username"], ip=client_ip(),
                 details=f"user {user['username']} (id {user_id}): " + (", ".join(changes) or "details edited"))
        flash(f"User {user['username']} updated.", "success")
        return redirect(url_for("admin.users"))
    form = {"full_name": user["full_name"], "username": user["username"], "role": user["role"],
            "department": user["department"], "is_active": bool(user["is_active"])}
    return render_template("user_form.html", user=user, form=form, departments=known_departments())


@bp.route("/audit")
@requires("view_audit")
def audit():
    action = request.args.get("action") or None
    conn = get_db()
    actions = [r[0] for r in conn.execute("SELECT DISTINCT action FROM audit_log ORDER BY action")]
    return render_template("audit.html", entries=db.list_audit(conn, limit=1000, action=action),
                           actions=actions, action=action)
