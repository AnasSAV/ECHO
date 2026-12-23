"""Health check wiring and logging hygiene."""
from types import SimpleNamespace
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
    from app.services import predictions

    records = []

    class Collect(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    handler = Collect(level=logging.DEBUG)
    app_logger = logging.getLogger("app")
    old_level = app_logger.level
    app_logger.addHandler(handler)
    app_logger.setLevel(logging.DEBUG)
    monkeypatch.setitem(predictions.MODEL_FUNCTIONS, "wav2vec2", lambda path: {"predicted_emotion": "neutral"})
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
        "assert not m._emotion_bundles and not m._whisper_bundles;"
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
    bundle.model = SimpleNamespace(generation_config=SimpleNamespace(is_multilingual=True))
    monkeypatch.setattr(mls.settings, "WHISPER_LANGUAGE", "en")
    assert bundle.generate_kwargs == {"task": "transcribe", "language": "en"}
    monkeypatch.setattr(mls.settings, "WHISPER_LANGUAGE", "")
    assert bundle.generate_kwargs == {"task": "transcribe"}
    bundle.model.generation_config.is_multilingual = False  # these refuse both options
    assert bundle.generate_kwargs == {}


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


async def test_embedding_vectors_are_sent_only_on_request(client, tmp_path, monkeypatch):
    import numpy as np
    from app.api.routes import embeddings
    from app.services import predictions
    for name in ("a.wav", "b.wav"):
        (tmp_path / name).write_bytes(name.encode())
    monkeypatch.setattr(embeddings, "resolve_file", lambda dataset, name, sid=None: tmp_path / name)

    async def fake(model, path):
        return np.arange(8.0) * len(path.name) + (path.name == "a.wav")

    monkeypatch.setattr(predictions, "embedding", fake)
    body = {"model": "wav2vec2", "dataset": "ravdess", "files": ["a.wav", "b.wav"], "n_components": 2}
    plain = (await client.post("/inferences/embeddings", json=body)).json()
    assert len(plain["reduced_embeddings"]) == 2
    assert all(e["embedding"] is None for e in plain["embeddings"])
    full = (await client.post("/inferences/embeddings", json={**body, "include_vectors": True})).json()
    assert len(full["embeddings"][0]["embedding"]) == 8


def test_metadata_is_read_again_only_when_it_changes(tmp_path, monkeypatch):
    import os
    from app.services import dataset_service
    csv = tmp_path / "meta.csv"
    csv.write_text("filename,text\na.mp3,one\n")
    monkeypatch.setitem(dataset_service.DATASET_PATHS, "common-voice", csv)
    rows = dataset_service.load_metadata("common-voice")
    rows[0]["text"] = "changed by a caller"
    assert dataset_service.load_metadata("common-voice")[0]["text"] == "one"
    csv.write_text("filename,text\na.mp3,two\n")
    os.utime(csv, ns=(1, 1))
    assert dataset_service.load_metadata("common-voice")[0]["text"] == "two"
