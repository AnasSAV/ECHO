"""Health check wiring and logging hygiene."""
import logging

from redis.exceptions import ConnectionError as RedisConnectionError

from app.core import redis as redis_module
from app.core.logging_config import configure_logging


async def test_health_uses_the_current_redis_client(client, monkeypatch):
    async def down():
        raise RedisConnectionError("down")

    assert (await client.get("/health")).json() == {"status": "ok", "redis": True}

    # The fixture's fake client is what the route must use; make only its ping fail
    monkeypatch.setattr(redis_module.redis, "ping", down)
    resp = await client.get("/health")
    assert resp.status_code == 503
    assert resp.json()["status"] == "degraded"


def test_app_logs_are_emitted():
    configure_logging()
    app_logger = logging.getLogger("app")
    assert app_logger.handlers
    assert app_logger.getEffectiveLevel() <= logging.INFO
    assert logging.getLogger("app.api.routes.inferences").isEnabledFor(logging.INFO)


async def test_session_id_is_not_logged(client, monkeypatch):
    from app.api.routes import inferences

    records = []

    class Collect(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    handler = Collect(level=logging.DEBUG)
    app_logger = logging.getLogger("app")
    old_level = app_logger.level
    app_logger.addHandler(handler)
    app_logger.setLevel(logging.DEBUG)
    monkeypatch.setitem(inferences.MODEL_FUNCTIONS, "wav2vec2", lambda path: {"predicted_emotion": "neutral"})
    try:
        sid = (await client.get("/session")).json()["sid"]
        await client.post("/inferences/run", json={
            "model": "wav2vec2", "dataset": "ravdess", "dataset_file": "03-01-01-01-01-01-16.wav",
        })
        await client.post("/inferences/attention-pairs", json={
            "model": "whisper-base", "dataset": "no-such-dataset", "dataset_file": "x.wav",
        })
        await client.get("/upload/dataset/list")
    finally:
        app_logger.removeHandler(handler)
        app_logger.setLevel(old_level)

    assert records, "expected the requests to log something"
    assert not [m for m in records if sid in m]
