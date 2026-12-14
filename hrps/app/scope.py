"""Data scope checks, used on EVERY data request (dataset ids, run ids, series names).

A Head of Department may only see datasets that contain their department, and only the
series of their own department (not the hospital total, not other departments). Any
attempt to reach other data by changing a URL or query parameter gets 403.
"""

from flask import abort, g

from app.auth import get_db
from db import database as db
from engine import TOTAL


def is_hod(user=None):
    user = user if user is not None else g.user
    return user["role"] == "head_of_department"


def visible_datasets(user=None):
    user = user if user is not None else g.user
    rows = db.list_datasets(get_db())
    if is_hod(user):
        rows = [r for r in rows if user["department"] in db.dataset_departments(r)]
    return rows


def dataset_or_403(dataset_id, user=None):
    """Return the dataset row if the user may see it; 404 if it does not exist, else 403."""
    user = user if user is not None else g.user
    try:
        dataset_id = int(dataset_id)
    except (TypeError, ValueError):
        abort(404)
    row = db.get_dataset(get_db(), dataset_id)
    if row is None:
        abort(404)
    if is_hod(user) and user["department"] not in db.dataset_departments(row):
        abort(403)
    return row


def allowed_series(dataset, user=None):
    user = user if user is not None else g.user
    if is_hod(user):
        return [user["department"]]
    return [TOTAL] + db.dataset_departments(dataset)


def series_or_403(dataset, series, user=None):
    """Default series: the total (or the HOD's department). Unknown series: 404; not allowed: 403."""
    user = user if user is not None else g.user
    allowed = allowed_series(dataset, user)
    if not series:
        return allowed[0]
    if series not in [TOTAL] + db.dataset_departments(dataset):
        abort(404)
    if series not in allowed:
        abort(403)
    return series


def filter_alerts(alerts, user=None):
    user = user if user is not None else g.user
    if is_hod(user):
        return [a for a in alerts if a["series"] == user["department"]]
    return alerts
