"""Aggregate counters shared by the API workers. No case-level inputs are persisted."""
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from settings import ROOT


@contextmanager
def connection():
    url = os.environ.get("DATABASE_URL")
    if url:
        import psycopg
        conn = psycopg.connect(url)
    else:
        path = Path(os.environ.get("MEDASSIST_DB", ROOT / "state" / "stats.sqlite3"))
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path, timeout=10)
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def initialize():
    with connection() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS totals
                     (id INTEGER PRIMARY KEY, requests BIGINT NOT NULL, milliseconds DOUBLE PRECISION NOT NULL)""")
        conn.execute("INSERT INTO totals VALUES (1, 0, 0) ON CONFLICT (id) DO NOTHING")


def record(ms):
    placeholder = "%s" if os.environ.get("DATABASE_URL") else "?"
    with connection() as conn:
        conn.execute("UPDATE totals SET requests=requests+1, milliseconds=milliseconds+" + placeholder + " WHERE id=1", (ms,))


def read():
    with connection() as conn:
        count, total = conn.execute("SELECT requests, milliseconds FROM totals WHERE id=1").fetchone()
    return {"requests": count, "total_ms": total, "mean_ms": total / count if count else 0}
