"""
Deletes uploads that no live session owns, and results that are no longer needed.

Ownership lives in Redis with the session's TTL; the files themselves don't expire.
Without this sweep every upload and every custom dataset stays on disk forever.
"""
import asyncio
import logging
import shutil
import time
from pathlib import Path

from ..core import redis as r
from ..core.security import UPLOAD_DIR, is_valid_sid
from ..core.settings import settings
from . import results
from .custom_dataset_service import SESSIONS_BASE_DIR, forget_session_datasets

logger = logging.getLogger(__name__)

# Nothing touched within a session's lifetime is deleted, whatever Redis says. Redis is a
# cache here: a restart, a flush or an eviction makes live sessions look expired.
MIN_AGE_SECONDS = settings.SESSION_TTL_SECONDS


async def _owned_upload_ids() -> set[str]:
    owned: set[str] = set()
    async for key in r.redis.scan_iter(match="sess:*:uploads"):
        owned |= set(await r.redis.smembers(key))
    return owned


async def _session_alive(sid: str) -> bool:
    return bool(await r.redis.exists(r.k_meta(sid)))


def _old_enough(path: Path, now: float) -> bool:
    """True if neither the path nor anything inside it changed within MIN_AGE_SECONDS."""
    try:
        newest = max(p.stat().st_mtime for p in (path, *path.rglob("*")))
    except FileNotFoundError:
        return False  # changing right now
    return now - newest > MIN_AGE_SECONDS


async def sweep_uploads(upload_dir: Path = UPLOAD_DIR, sessions_dir: Path = SESSIONS_BASE_DIR) -> dict:
    """Remove unowned upload files and datasets of expired sessions. Returns counts."""
    now = time.time()
    owned = await _owned_upload_ids()
    removed_files = 0
    for path in upload_dir.iterdir() if upload_dir.exists() else ():
        if path.is_file() and path.name not in owned and _old_enough(path, now):
            path.unlink(missing_ok=True)
            removed_files += 1

    removed_sessions = 0
    for session_dir in sessions_dir.iterdir() if sessions_dir.exists() else ():
        if not session_dir.is_dir() or not is_valid_sid(session_dir.name):
            continue
        if not await _session_alive(session_dir.name) and _old_enough(session_dir, now):
            forget_session_datasets(session_dir.name)
            await asyncio.to_thread(shutil.rmtree, session_dir, True)
            removed_sessions += 1

    if removed_files or removed_sessions:
        logger.info("Upload sweep removed %d files and %d expired session folders", removed_files, removed_sessions)
    return {"files": removed_files, "sessions": removed_sessions}


async def sweep_periodically(interval_seconds: int) -> None:
    while True:
        try:
            await sweep_uploads()
            await asyncio.to_thread(results.prune)
        except Exception:
            logger.exception("Upload sweep failed")
        await asyncio.sleep(interval_seconds)
