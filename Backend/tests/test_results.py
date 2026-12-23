"""Stored results: kept over restarts, shared, and forgotten when they should be."""
import asyncio
import sqlite3
import time

import pytest

from app.core import database as db
from app.core.settings import settings
from app.core.work import Lane
from app.services import results
from app.services.dataset_catalog import DATA_DIR

OURS = DATA_DIR / "ravdess_subset" / "x.wav"


def _age(key, seconds):
    db.database().execute("UPDATE results SET used_at = ? WHERE key = ?", (time.time() - seconds, key))


def test_results_survive_a_restart(tmp_path, monkeypatch):
    big = {"matrix": [[0.25] * 100] * 100, "text": "ünï"}
    results.put("whisper-base", "big", big, OURS)
    results.put("whisper-base", "small", {"prediction": "z"}, OURS)
    db.database().close()
    monkeypatch.setattr(db, "_database", db.Database(tmp_path / "echo-test.db"))
    assert results.get_many("whisper-base", ["small", "none", "big"]) == [{"prediction": "z"}, None, big]
    assert results.get("wav2vec2", "small") is None
    size = db.database().query("SELECT LENGTH(payload) FROM results WHERE key = 'big'")[0][0]
    assert size < 2000  # compressed


def test_many_keys_at_once():
    for i in range(0, 1200, 100):
        results.put("m", f"k{i}", i, OURS)
    found = results.get_many("m", [f"k{i}" for i in range(1200)])
    assert [f for f in found if f is not None] == list(range(0, 1200, 100))


def test_results_of_users_files_expire(tmp_path):
    for key, path in (("own", tmp_path / "a.wav"), ("used", tmp_path / "b.wav"), ("ours", OURS)):
        results.put("m", key, 1, path)
        _age(key, settings.SESSION_TTL_SECONDS + 60)
    results.get("m", "used")  # counts as a use
    assert results.prune() == 1
    assert results.get_many("m", ["own", "used", "ours"]) == [None, 1, 1]
    # The same audio in a built-in dataset: kept from then on
    results.put("m", "used", 1, OURS)
    results.put("m", "used", 1, tmp_path / "b.wav")
    _age("used", settings.SESSION_TTL_SECONDS + 60)
    assert results.prune() == 0


def test_least_used_results_go_when_there_are_too_many(monkeypatch):
    for i in range(10):
        results.put("m", f"k{i}", "x" * 1000 + str(i), OURS)
        _age(f"k{i}", 100 - i)
    monkeypatch.setattr(settings, "MAX_RESULTS_MB", 0.005)
    results.prune()
    left = [i for i, r in enumerate(results.get_many("m", [f"k{i}" for i in range(10)])) if r is not None]
    assert left and left == list(range(10 - len(left), 10)) and len(left) < 6


async def test_computing_once_for_everyone_and_again_on_request():
    lane, calls = Lane("test"), []

    def compute(value):
        calls.append(value)
        time.sleep(0.02)
        return {"value": len(calls)}

    ask = lambda **options: results.get_or_compute(lane, "m", "k", OURS, compute, 1, **options)
    assert await asyncio.gather(*(ask() for _ in range(5))) == [{"value": 1}] * 5
    assert await ask() == {"value": 1}
    assert await ask(fresh=True) == {"value": 2}
    assert await ask() == {"value": 2} and len(calls) == 2


async def test_failures_are_not_stored():
    lane = Lane("test")

    def fail():
        raise RuntimeError("broke")

    with pytest.raises(RuntimeError):
        await results.get_or_compute(lane, "m", "k", OURS, fail)
    assert await results.get_or_compute(lane, "m", "k", OURS, lambda: "fine") == "fine"


def test_a_failed_transaction_changes_nothing():
    with pytest.raises(sqlite3.IntegrityError):
        with db.database().transaction() as connection:
            for _ in range(2):
                connection.execute("INSERT INTO datasets (sid, name, created_at) VALUES ('s', 'n', 't')")
    assert db.database().query("SELECT * FROM datasets") == []


def test_a_database_of_a_newer_version_is_refused(tmp_path):
    path = tmp_path / "newer.db"
    with sqlite3.connect(path) as connection:
        connection.execute(f"PRAGMA user_version = {len(db.MIGRATIONS) + 1}")
    with pytest.raises(RuntimeError, match="newer version"):
        db.Database(path)


def test_the_database_cannot_be_downloaded():
    """Files directly in uploads/ are served, and swept when no session owns them"""
    from pathlib import Path
    from app.core.security import UPLOAD_DIR
    assert UPLOAD_DIR.resolve() not in Path(settings.DATABASE_PATH).resolve().parents
