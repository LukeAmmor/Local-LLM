"""Empty the chats and the audit log before recording the demo video.

What: deletes every row of `chats`, `chat_turns` and `audit_log` in the app's
SQLite database (settings db_path, data/app.db). It keeps the users, the list
of documents and the index registry, so nothing has to be seeded or ingested
again, and it does not touch Qdrant.

Why: after weeks of tests the sidebar and the audit log are full of old
questions. The video should start from an empty app.

How:
  1. show how many rows will be deleted and ask for a confirmation,
  2. copy the whole database to data/app-backup-<date>-<time>.db (gitignored)
     with SQLite's own backup function, which gives a correct copy even while
     the API is running (a plain file copy could catch it in mid-write),
  3. check that the copy holds the same number of rows; stop if it does not,
  4. delete the rows in ONE transaction: either all three tables are emptied
     or nothing changes.
An emptied table counts from 1 again: the first question of the video is
audit entry 1.

Usage:
    uv run python scripts/reset_demo.py          # asks before deleting
    uv run python scripts/reset_demo.py --yes    # no question
Then reload the browser tab: an open page still shows the old chats.
To go back: stop the API and copy the backup file over data/app.db.
"""

import argparse
import sqlite3
import sys
from contextlib import closing
from datetime import datetime
from pathlib import Path

from app.config import get_settings

EMPTIED = ("chats", "chat_turns", "audit_log")
KEPT = ("users", "documents", "indexed_documents")


def count_rows(connection: sqlite3.Connection) -> dict[str, int]:
    # The table names are the constants above, never user input.
    return {table: connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] for table in EMPTIED + KEPT}


def back_up(connection: sqlite3.Connection, db_path: Path) -> Path:
    """Copy the database next to the original and check the copy. Returns its path."""
    backup_path = db_path.with_name(f"{db_path.stem}-backup-{datetime.now():%Y%m%d-%H%M%S}.db")
    if backup_path.exists():
        raise RuntimeError(f"{backup_path} already exists: nothing was deleted")
    with closing(sqlite3.connect(backup_path)) as copy:
        connection.backup(copy)
        if count_rows(copy) != count_rows(connection):
            raise RuntimeError(f"the backup {backup_path} is not complete: nothing was deleted")
    return backup_path


def reset(db_path: Path) -> Path:
    """Back up the database, then empty the chats and the audit log. Returns the backup's path."""
    with closing(sqlite3.connect(db_path)) as connection:
        backup_path = back_up(connection, db_path)
        with connection:  # one transaction: committed at the end, undone on an error
            for table in EMPTIED:
                connection.execute(f"DELETE FROM {table}")
    return backup_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Empty the chats and the audit log (a backup is made first).")
    parser.add_argument("--yes", action="store_true", help="do not ask for a confirmation")
    args = parser.parse_args()

    db_path = get_settings().db_path
    if not db_path.exists():  # sqlite3.connect would silently create an empty database
        print(f"Error: {db_path} does not exist.")
        return 1
    with closing(sqlite3.connect(db_path)) as connection:
        rows = count_rows(connection)
    print(db_path)
    print("  to delete: " + ", ".join(f"{rows[t]} {t}" for t in EMPTIED))
    print("  kept:      " + ", ".join(f"{rows[t]} {t}" for t in KEPT))
    if not args.yes and input("Type yes to back up and delete: ").strip().lower() != "yes":
        print("Nothing was changed.")
        return 1

    backup_path = reset(db_path)
    print(f"Done. Backup: {backup_path}")
    print("Reload the browser tab: an open page still shows the old chats.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
