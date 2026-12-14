"""Create the first administrator account.

    python scripts/create_admin.py

Asks for the username, full name and password (typed twice, not shown on screen).
There is no default password anywhere in the system.
"""

import getpass
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from werkzeug.security import generate_password_hash  # noqa: E402

from app import create_app  # noqa: E402
from app.auth import password_problem  # noqa: E402
from db import database as db  # noqa: E402


def main():
    app = create_app()                      # creates instance/, the secret key and the database if needed
    conn = db.connect(app.config["DATABASE"])
    username = input("Administrator username: ").strip()
    full_name = input("Full name: ").strip() or username
    while True:
        pw = getpass.getpass("Password (at least 8 characters, letters and numbers): ")
        problem = password_problem(pw)
        if problem:
            print(problem)
            continue
        if getpass.getpass("Password again: ") != pw:
            print("The passwords do not match.")
            continue
        break
    try:
        uid = db.create_user(conn, username, full_name, generate_password_hash(pw), "admin",
                             must_change_password=False)
    except sqlite3.IntegrityError:
        print(f"A user called '{username}' already exists.")
        sys.exit(1)
    db.audit(conn, "user_created", user_id=uid, username=username, details="administrator created with create_admin.py")
    print(f"Administrator '{username}' created.")


if __name__ == "__main__":
    main()
