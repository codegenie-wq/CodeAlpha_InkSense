import csv
import io
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KINDS = ("character", "image", "document", "batch")


@contextmanager
def database():
    path = Path(os.environ.get("INKSENSE_HISTORY_DB", ROOT / "runtime/history.sqlite3"))
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=10)
    db.row_factory = sqlite3.Row
    try:
        with db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL, kind TEXT NOT NULL,
                    output TEXT NOT NULL, confidence REAL, model TEXT NOT NULL,
                    latency_ms REAL NOT NULL, thumbnail TEXT, payload TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS history_timestamp ON history(timestamp);
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY, value INTEGER NOT NULL
                );
            """)
            yield db
    finally:
        db.close()


def retention(db):
    row = db.execute("SELECT value FROM settings WHERE key='retention'").fetchone()
    return row[0] if row else -1


def prune(db, days):
    if days > 0:
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        db.execute("DELETE FROM history WHERE timestamp < ?", (cutoff.isoformat(),))


def configure(days=None):
    with database() as db:
        if days is not None:
            db.execute("INSERT OR REPLACE INTO settings VALUES ('retention', ?)", (days,))
            prune(db, days)
        return retention(db)


def save(kind, result, thumbnail):
    with database() as db:
        # Start a write transaction before checking retention to serialize preference updates.
        db.execute("BEGIN IMMEDIATE")
        days = retention(db)
        if days == 0:
            return None
        prune(db, days)
        row = db.execute(
            """INSERT INTO history (timestamp, kind, output, confidence, model,
               latency_ms, thumbnail, payload) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (datetime.now(timezone.utc).isoformat(), kind,
             result.get("prediction", result.get("text", "")), result.get("confidence"),
             result["model"], result["latency_ms"], thumbnail,
             json.dumps(result, ensure_ascii=False, allow_nan=False)),
        )
        return row.lastrowid


def list_entries(q="", kind=None, sort="newest", limit=50, offset=0):
    clauses, parameters = [], []
    if q:
        clauses.append("instr(lower(output || ' ' || model), lower(?)) > 0")
        parameters.append(q)
    if kind:
        clauses.append("kind = ?")
        parameters.append(kind)
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    order = "ASC" if sort == "oldest" else "DESC"
    with database() as db:
        prune(db, retention(db))
        total = db.execute(f"SELECT count(*) FROM history{where}", parameters).fetchone()[0]
        rows = db.execute(
            f"""SELECT id, timestamp, kind, output, confidence, model, latency_ms, thumbnail
                 FROM history{where} ORDER BY id {order} LIMIT ? OFFSET ?""",
            [*parameters, limit, offset],
        )
        return {"total": total, "items": [dict(row) for row in rows]}


def summary():
    with database() as db:
        prune(db, retention(db))
        return dict(db.execute("SELECT kind, count(*) FROM history GROUP BY kind").fetchall())


def get_entry(entry_id):
    with database() as db:
        prune(db, retention(db))
        row = db.execute("SELECT * FROM history WHERE id = ?", (entry_id,)).fetchone()
        if row:
            entry = dict(row)
            entry["result"] = json.loads(entry.pop("payload"))
            return entry
    return None


def remove(entry_id=None):
    with database() as db:
        if entry_id is None:
            return db.execute("DELETE FROM history").rowcount
        return db.execute("DELETE FROM history WHERE id=?", (entry_id,)).rowcount


def csv_bytes(rows, fields):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({
            field: "'" + value if isinstance(value, str) and
            (value.startswith(("\t", "\r", "\n")) or value.lstrip().startswith(("=", "+", "-", "@")))
            else value
            for field, value in row.items()
        })
    return buffer.getvalue().encode("utf-8-sig")

