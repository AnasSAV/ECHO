"""The upload sweep deletes only what no live session owns."""
import os
import time
import uuid

from app.core import redis as r
from app.services.upload_cleanup import GRACE_SECONDS, sweep_uploads


def _old(path):
    t = time.time() - GRACE_SECONDS - 60
    os.utime(path, (t, t))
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
    fresh = uploads / "fresh.wav"; fresh.write_bytes(b"x")  # within the grace period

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
