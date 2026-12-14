"""Back up the database to a dated file.

    python scripts/backup_db.py              -> instance/backups/hrps_YYYY-MM-DD_HHMMSS.db
    python scripts/backup_db.py D:/backups   -> a folder of your choice (e.g. a USB drive)

Uses SQLite's online backup, so it is safe while the system is running.
Keep backups somewhere safe: they contain the hospital's financial data.
"""

import sqlite3
import sys
from datetime import datetime
from pathlib import Path

HRPS = Path(__file__).resolve().parents[1]


def backup(target_dir=None):
    source = HRPS / "instance" / "hrps.db"
    if not source.exists():
        raise SystemExit(f"No database found at {source}")
    target_dir = Path(target_dir) if target_dir else HRPS / "instance" / "backups"
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"hrps_{datetime.now():%Y-%m-%d_%H%M%S}.db"
    with sqlite3.connect(source) as src, sqlite3.connect(target) as dst:
        src.backup(dst)
    return target


if __name__ == "__main__":
    print("Backup written to", backup(sys.argv[1] if len(sys.argv) > 1 else None))
