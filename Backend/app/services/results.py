"""
Results of the models, kept in the database.

Keys are made of the audio's contents and everything else that a result depends on. When code
changes what a result contains or means, its key needs a new version number.
"""
import json
import logging
import re
import time
import zlib
from pathlib import Path
from typing import Any, Callable, Optional

from app.core.database import database
from app.core.settings import settings
from app.core.work import Lane
from app.services.dataset_catalog import DATA_DIR
from app.services.model_registry import OWN, own_specs

logger = logging.getLogger(__name__)

_OWN_MODEL = re.compile(re.escape(OWN) + r"[0-9a-f]+")   # the key of every result names its model
_COMPRESS_OVER = 2048   # bytes
_TOUCH_AFTER = 60 * 60  # seconds; how exact the time of the last use is


def _pack(payload: Any) -> bytes:
    text = json.dumps(payload, separators=(",", ":")).encode()
    # JSON never starts with a "z"
    return b"z" + zlib.compress(text, 1) if len(text) > _COMPRESS_OVER else text


def _unpack(blob: bytes) -> Any:
    return json.loads(zlib.decompress(blob[1:]) if blob[:1] == b"z" else blob)


def get_many(namespace: str, keys: list[str]) -> list[Optional[Any]]:
    """The stored results in the order asked for, None where there is none."""
    found = {}
    now = time.time()
    for start in range(0, len(keys), 500):
        part = keys[start:start + 500]
        marks = ",".join("?" * len(part))
        rows = database().query(
            f"SELECT key, payload, used_at FROM results WHERE namespace = ? AND key IN ({marks})", (namespace, *part))
        found.update({row["key"]: row["payload"] for row in rows})
        if any(now - row["used_at"] > _TOUCH_AFTER for row in rows):
            database().execute(
                f"UPDATE results SET used_at = ? WHERE namespace = ? AND key IN ({marks})", (now, namespace, *part))
    return [_unpack(found[key]) if key in found else None for key in keys]


def get(namespace: str, key: str) -> Optional[Any]:
    return get_many(namespace, [key])[0]


def put(namespace: str, key: str, payload: Any, path: Path | str) -> None:
    """
    `path`: the audio that the result is about. Results for the built-in datasets are kept for
    good; those for users' own files and by their own models are forgotten a while after their last use.
    """
    own = _OWN_MODEL.search(key)
    if own and own[0] not in own_specs:
        return   # the model was removed while it worked on this
    keep = not own and DATA_DIR.resolve() in Path(path).resolve().parents
    database().execute(
        """INSERT INTO results (namespace, key, payload, keep, used_at) VALUES (?, ?, ?, ?, ?)
           ON CONFLICT (namespace, key) DO UPDATE
           SET payload = excluded.payload, keep = MAX(keep, excluded.keep), used_at = excluded.used_at""",
        (namespace, key, _pack(payload), keep, time.time()))


async def get_or_compute(lane: Lane, namespace: str, key: str, path: Path | str,
                         compute: Callable, *args, fresh: bool = False) -> Any:
    """
    The stored result, or else `compute(*args)`, run in `lane` and then stored. The result is
    stored even if whoever asked has left in the meantime. `fresh` replaces what is stored.
    """
    if not fresh and (stored := get(namespace, key)) is not None:
        return stored

    def work():
        # Someone else may have finished the same while this was waiting
        if not fresh and (stored := get(namespace, key)) is not None:
            return stored
        result = compute(*args)
        put(namespace, key, result, path)
        return result

    return await lane.run(work, key=(namespace, key, fresh))


def forget(model: str) -> None:
    """Deletes the results of a user's own model."""
    if not _OWN_MODEL.fullmatch(model):
        raise ValueError(f"{model} isn't a user's own model")
    database().execute("DELETE FROM results WHERE instr(key, ?) > 0", (model,))


def prune() -> int:
    """Forgets results of users' files that expired, and the least used ones when there are too many."""
    db = database()
    removed = db.execute("DELETE FROM results WHERE keep = 0 AND used_at < ?",
                         (time.time() - settings.SESSION_TTL_SECONDS,))
    limit = settings.MAX_RESULTS_MB * 1024 * 1024
    excess = db.query("SELECT COALESCE(SUM(LENGTH(payload)), 0) FROM results")[0][0] - limit
    if excess > 0:
        # Down to 90%, so that it doesn't happen again right away
        excess += limit // 10
        with db.transaction() as connection:
            rows = connection.execute("SELECT namespace, key, LENGTH(payload) FROM results ORDER BY used_at")
            leaving = []
            for namespace, key, size in rows:
                if excess <= 0:
                    break
                leaving.append((namespace, key))
                excess -= size
            connection.executemany("DELETE FROM results WHERE namespace = ? AND key = ?", leaving)
            removed += len(leaving)
    if removed:
        logger.info("Forgot %d stored results", removed)
    return removed
