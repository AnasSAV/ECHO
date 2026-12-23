"""The upload sweep deletes only what no live session owns."""
import os
import time
import uuid

from app.core import redis as r
from app.services.upload_cleanup import MIN_AGE_SECONDS, sweep_uploads


def _old(path):
    """Age a path and everything in it past the minimum age."""
    t = time.time() - MIN_AGE_SECONDS - 60
    for p in (*path.rglob("*"), path):
        os.utime(p, (t, t))
    return path


async def test_sweep_keeps_owned_and_recent_files_and_live_sessions(tmp_path):
    uploads = tmp_path / "uploads"
    sessions = uploads / "sessions"
    sessions.mkdir(parents=True)

    live_sid, dead_sid = uuid.uuid4().hex, uuid.uuid4().hex
    await r.ensure_session(live_sid)
    await r.record_upload(live_sid, "owned.wav")

    owned = uploads / "owned.wav"; owned.write_bytes(b"x"); _old(owned)
    orphan = uploads / "orphan.wav"; orphan.write_bytes(b"x"); _old(orphan)
    fresh = uploads / "fresh.wav"; fresh.write_bytes(b"x")  # within a session lifetime

    live_dir = sessions / live_sid; (live_dir / "ds").mkdir(parents=True); _old(live_dir)
    dead_dir = sessions / dead_sid; (dead_dir / "ds").mkdir(parents=True); _old(dead_dir)
    other = sessions / "not-a-session"; other.mkdir(); _old(other)

    counts = await sweep_uploads(uploads, sessions)

    assert counts == {"files": 1, "sessions": 1}
    assert owned.exists() and fresh.exists() and not orphan.exists()
    assert live_dir.exists() and not dead_dir.exists() and other.exists()


async def test_session_activity_keeps_uploads_owned():
    sid = uuid.uuid4().hex
    await r.record_upload(sid, "a.wav")
    await r.redis.expire(r.k_uploads(sid), 5)
    await r.ensure_session(sid)  # any request in the session
    assert await r.redis.ttl(r.k_uploads(sid)) > 5


async def test_losing_redis_does_not_delete_current_work(tmp_path):
    """After a Redis restart or flush every session looks expired; recent data must survive."""
    uploads = tmp_path / "uploads"
    sessions = uploads / "sessions"
    dataset = sessions / uuid.uuid4().hex / "datasets" / "mine"
    dataset.mkdir(parents=True)
    _old(sessions)  # old folders...
    (dataset / "clip.wav").write_bytes(b"x")  # ...with a recently added file
    (uploads / "recent.wav").write_bytes(b"x")
    await r.redis.flushdb()

    assert await sweep_uploads(uploads, sessions) == {"files": 0, "sessions": 0}
    assert (dataset / "clip.wav").exists() and (uploads / "recent.wav").exists()
