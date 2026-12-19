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


def test_models_are_not_loaded_at_import():
    import subprocess
    import sys
    code = (
        "import app.main, app.services.model_loader_service as m;"
        "assert m._emotion_bundle is None and not m._whisper_bundles;"
        "print('lazy')"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120,
                         env={**__import__("os").environ, "HF_HUB_OFFLINE": "1"})
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().endswith("lazy")


def test_preload_runs_in_background(monkeypatch):
    import threading
    from fastapi.testclient import TestClient
    from app import main
    from app.services import model_loader_service as mls

    started = threading.Event()
    seen = []

    def fake_preload(names):
        seen.append(list(names))
        started.set()

    monkeypatch.setattr(mls, "preload_models", fake_preload)
    monkeypatch.setattr(main.settings, "PRELOAD_MODELS", "wav2vec2, whisper-base")
    monkeypatch.setattr(main.settings, "UPLOAD_SWEEP_INTERVAL_SECONDS", 0)
    with TestClient(main.app):
        assert started.wait(5)
    assert seen == [["wav2vec2", "whisper-base"]]


def test_whisper_decodes_in_configured_language(monkeypatch):
    from app.services import model_loader_service as mls

    bundle = mls.WhisperBundle.__new__(mls.WhisperBundle)  # no weights needed
    monkeypatch.setattr(mls.settings, "WHISPER_LANGUAGE", "en")
    assert bundle.generate_kwargs == {"task": "transcribe", "language": "en"}
    monkeypatch.setattr(mls.settings, "WHISPER_LANGUAGE", "")
    assert bundle.generate_kwargs == {"task": "transcribe"}


def test_sweeper_starts_and_stops_with_the_app(monkeypatch):
    import asyncio
    from fastapi.testclient import TestClient
    from app import main
    from app.services import upload_cleanup

    calls = []

    async def fake_sweep(interval):
        calls.append(interval)
        await asyncio.sleep(3600)

    monkeypatch.setattr(upload_cleanup, "sweep_periodically", fake_sweep)
    monkeypatch.setattr(main.settings, "PRELOAD_MODELS", "")
    monkeypatch.setattr(main.settings, "UPLOAD_SWEEP_INTERVAL_SECONDS", 123)
    with TestClient(main.app):
        pass  # shutdown must cancel the sleeping task without hanging
    assert calls == [123]
