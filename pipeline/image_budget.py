"""One persistent acquisition counter for development and final solver runs."""
import argparse
import atexit
from contextlib import closing, contextmanager
import fcntl
import os
from pathlib import Path
import sqlite3
import threading

LIMIT = 3000

DEFAULT_LEDGER = Path(__file__).resolve().parents[1] / "runs" / "images.sqlite3"
_worker = threading.local()


@atexit.register
def _close_worker_ledger():
    if hasattr(_worker, "db"):
        _worker.db.close()
        del _worker.db, _worker.key


@contextmanager
def _connection(ledger):
    """Keep the per-worker ledger open without changing the shared default."""
    if (os.fspath(ledger) != os.environ.get("EDMORE_IMAGE_LEDGER")
            or threading.current_thread() is not threading.main_thread()):
        with closing(sqlite3.connect(ledger, timeout=30)) as db:
            yield db
        return

    path = Path(ledger).resolve()
    key = (os.getpid(), path)
    if getattr(_worker, "key", None) != key:
        _close_worker_ledger()
        db = sqlite3.connect(path, timeout=30)
        try:
            db.execute("PRAGMA journal_mode=WAL").fetchone()
            db.execute("PRAGMA synchronous=FULL")
        except Exception:
            db.close()
            raise
        _worker.db = db
        _worker.key = key
    yield _worker.db


@contextmanager
def _transaction(ledger):
    lock = Path(str(Path(ledger).resolve()) + ".lock")
    with lock.open("ab") as gate:
        fcntl.flock(gate, fcntl.LOCK_EX)
        with _connection(ledger) as db, db:
            db.execute("BEGIN IMMEDIATE")
            yield db


def account(count=0, path=None):
    if count < 0:
        raise ValueError("count must be nonnegative")
    ledger = path or os.environ.get("EDMORE_IMAGE_LEDGER") or DEFAULT_LEDGER
    Path(ledger).parent.mkdir(parents=True, exist_ok=True)
    with _transaction(ledger) as db:
        db.execute("CREATE TABLE IF NOT EXISTS budget (id INTEGER PRIMARY KEY, used INTEGER NOT NULL)")
        db.execute("INSERT OR IGNORE INTO budget VALUES (1, 0)")
        used, = db.execute("SELECT used FROM budget WHERE id=1").fetchone()
        if used + count > LIMIT:
            raise RuntimeError(f"Image budget exhausted: {used}/{LIMIT} slots reserved")
        if count:
            db.execute("UPDATE budget SET used=used+? WHERE id=1", (count,))
    return used + count


def acquire(column, **kwargs):

    account(1)
    return column.acquire(**kwargs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--account-existing", type=int, default=0,
                        help="add this many previously unrecorded exposures once")
    used = account(parser.parse_args().account_existing)
    print(f"{used}/{LIMIT} reserved, {LIMIT-used} available")
