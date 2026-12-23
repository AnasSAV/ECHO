"""
Model loading and shared-model safety.

Whisper is loaded once per process and shared by transcription, attention, embeddings and
saliency; the shared models are used under a lock and never moved off their device.
"""
import threading
from httpx import ASGITransport
import uuid
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from app.core.security import UPLOAD_DIR
from app.services import model_loader_service as mls
from app.services import saliency_service

BASE = mls.WHISPER_MODEL_IDS["base"]


@pytest.fixture
def speechlike_wav():
    """A short voiced-looking signal (harmonics with an envelope), written into uploads/."""
    sr = 16000
    t = np.linspace(0, 1.5, int(1.5 * sr), endpoint=False)
    env = 0.5 * (1 - np.cos(2 * np.pi * t / 1.5))
    audio = sum(np.sin(2 * np.pi * f * t) / k for k, f in enumerate((180, 360, 540, 720), 1))
    audio = (0.2 * env * audio).astype(np.float32)
    path = UPLOAD_DIR / f"{uuid.uuid4()}.wav"
    sf.write(path, audio, sr)
    yield path
    path.unlink(missing_ok=True)


# --- Whisper is loaded once ----------------------------------------------------------

def test_whisper_bundle_is_loaded_once_and_reused(monkeypatch):
    loads = []

    class FakeBundle:
        def __init__(self, model_id):
            loads.append(model_id)

    monkeypatch.setattr(mls, "WhisperBundle", FakeBundle)
    monkeypatch.setattr(mls, "_whisper_bundles", {})
    monkeypatch.setattr(mls, "_whisper_load_locks", {})

    results = []
    threads = [threading.Thread(target=lambda: results.append(mls.get_whisper("m"))) for _ in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    assert loads == ["m"]
    assert all(b is results[0] for b in results)


def test_loading_one_whisper_does_not_block_another(monkeypatch):
    slow_started, release = threading.Event(), threading.Event()

    class FakeBundle:
        def __init__(self, model_id):
            if model_id == "slow":
                slow_started.set()
                release.wait(10)

    monkeypatch.setattr(mls, "WhisperBundle", FakeBundle)
    monkeypatch.setattr(mls, "_whisper_bundles", {})
    monkeypatch.setattr(mls, "_whisper_load_locks", {})

    slow = threading.Thread(target=mls.get_whisper, args=("slow",))
    slow.start()
    assert slow_started.wait(5)
    fast = threading.Thread(target=mls.get_whisper, args=("fast",))
    fast.start()
    fast.join(2)
    finished_while_slow_loading = not fast.is_alive()
    release.set()
    slow.join()
    fast.join()
    assert finished_while_slow_loading


@pytest.mark.models
def test_transcription_does_not_load_models_per_request(speechlike_wav, monkeypatch):
    bundle = mls.get_whisper(BASE)  # loaded once up front

    def fail(*args, **kwargs):
        raise AssertionError("a model was loaded during a request")

    monkeypatch.setattr(mls.WhisperForConditionalGeneration, "from_pretrained", fail)
    monkeypatch.setattr(mls.WhisperProcessor, "from_pretrained", fail)

    assert isinstance(mls.transcribe_whisper_base(str(speechlike_wav)), str)
    result = mls.transcribe_whisper_with_attention(str(speechlike_wav), "base")
    assert result["attention"] is not None
    assert len(result["attention"]) == bundle.model.config.decoder_layers
    assert mls.extract_whisper_embeddings(str(speechlike_wav), "base").shape == (bundle.model.config.d_model,)


def test_one_whisper_copy_serves_every_feature():
    assert not hasattr(mls, "get_whisper_base_models")
    assert not hasattr(mls, "get_whisper_large_models")
    source = Path(mls.__file__).read_text()
    # Whisper weights are loaded in exactly one place: WhisperBundle
    assert source.count("WhisperProcessor.from_pretrained(") == 1
    assert source.count("WhisperForConditionalGeneration.from_pretrained(") == 1


# --- Large model runs in fp16: inputs must follow ------------------------------------

@pytest.mark.models
def test_features_follow_model_dtype(speechlike_wav):
    bundle = mls.get_whisper(BASE)
    audio, _ = sf.read(speechlike_wav, dtype="float32")
    feats = bundle.features(audio)
    assert feats.dtype == bundle.dtype
    assert feats.device == bundle.model.device


@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="whisper-large is fp16 only on GPU")
@pytest.mark.models
def test_whisper_large_embeddings_and_saliency_work(speechlike_wav):
    emb = mls.extract_whisper_embeddings(str(speechlike_wav), "large")
    assert emb.dtype == np.float32 and emb.shape == (1280,) and np.isfinite(emb).all()

    sal = saliency_service.generate_saliency(str(speechlike_wav), "whisper-large")
    assert sal["model"] == "whisper-large" and sal["segments"]
    assert np.isfinite(sal["series"]).all()


# --- Shared models are never mutated --------------------------------------------------

@pytest.mark.models
def test_wav2vec2_saliency_oom_retry_keeps_model_on_device(speechlike_wav, monkeypatch):
    device_before = next(mls.get_emotion().model.parameters()).device
    calls = []
    real_attribute = saliency_service.IntegratedGradients.attribute

    def flaky_attribute(self, *args, **kwargs):
        calls.append(kwargs.get("n_steps"))
        if len(calls) == 1:
            raise RuntimeError("CUDA out of memory. Tried to allocate 1 GiB")
        return real_attribute(self, *args, **kwargs)

    monkeypatch.setattr(saliency_service.IntegratedGradients, "attribute", flaky_attribute)
    result = saliency_service.generate_saliency(str(speechlike_wav), "wav2vec2")

    assert calls == [32, 8]
    assert result["segments"]
    assert next(mls.get_emotion().model.parameters()).device == device_before


@pytest.mark.models
def test_whisper_saliency_does_not_change_model_state(speechlike_wav):
    model = mls.get_whisper(BASE).model
    saliency_service.generate_saliency(str(speechlike_wav), "whisper-base")
    assert not model.training
    assert not getattr(model.model, "gradient_checkpointing", False)
    assert not getattr(model.model.encoder, "gradient_checkpointing", False)


@pytest.mark.models
def test_shared_models_are_used_under_a_lock(speechlike_wav, monkeypatch):
    """Two threads never run the emotion model at the same time."""
    active, peak = [0], [0]
    guard = threading.Lock()
    real_forward = mls.get_emotion().model.forward

    def counting_forward(*args, **kwargs):
        with guard:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        try:
            return real_forward(*args, **kwargs)
        finally:
            with guard:
                active[0] -= 1

    monkeypatch.setattr(mls.get_emotion().model, "forward", counting_forward)
    threads = [threading.Thread(target=mls.predict_emotion_wave2vec, args=(str(speechlike_wav),)) for _ in range(6)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert peak[0] == 1


# --- Upload responds without waiting for embeddings -----------------------------------

async def test_upload_returns_before_embeddings_and_caches_them_after(speechlike_wav, monkeypatch):
    from httpx import AsyncClient
    from app.main import app
    from app.api.routes import embeddings, upload

    response_sent = []
    seen_by_embedding = []

    async def recording_app(scope, receive, send):
        async def wrapped_send(message):
            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body"):
                response_sent.append(True)
        await app(scope, receive, wrapped_send)

    async def slow_embedding(model, path):
        seen_by_embedding.append((model, Path(path).name, bool(response_sent)))

    async def fake_inference(model, file_path, *args, **kwargs):
        return {"model": model, "prediction": "ok"}

    monkeypatch.setattr(embeddings, "get_or_compute_embedding", slow_embedding)
    monkeypatch.setattr(upload, "run_inference", fake_inference)

    async with AsyncClient(transport=ASGITransport(app=recording_app), base_url="http://test") as client:
        await client.get("/session")
        resp = await client.post(
            "/upload",
            files={"file": ("clip.wav", speechlike_wav.read_bytes(), "audio/wav")},
            data={"model": "wav2vec2"},
        )

    assert resp.status_code == 200
    body = resp.json()
    (UPLOAD_DIR / body["file_id"]).unlink(missing_ok=True)
    assert body["prediction"] == {"model": "wav2vec2", "prediction": "ok"}
    assert body["duration"] == pytest.approx(1.5, abs=0.01)
    assert body["sample_rate"] == 16000
    # The embedding job ran, for the uploaded file, after the response had been sent
    assert seen_by_embedding == [("wav2vec2", body["file_id"], True)]


async def test_embedding_endpoint_and_upload_share_one_cache(client, speechlike_wav, monkeypatch):
    from app.api.routes import embeddings

    calls = []

    def fake_extract(path):
        calls.append(path)
        return np.ones(4, dtype=np.float32)

    monkeypatch.setattr(embeddings, "extract_wav2vec2_embeddings", fake_extract)
    await embeddings.get_or_compute_embedding("wav2vec2", speechlike_wav)  # what the upload task does

    resp = await client.post("/inferences/embeddings/single",
                             json={"model": "wav2vec2", "file_path": str(speechlike_wav)})
    assert resp.status_code == 200
    assert resp.json()["embedding"] == [1.0, 1.0, 1.0, 1.0]
    assert len(calls) == 1


@pytest.mark.models
def test_attention_paths_switch_to_eager_and_back(speechlike_wav):
    bundle = mls.get_whisper(BASE)
    assert bundle.model.config._attn_implementation == "sdpa"

    result = mls.transcribe_whisper_with_attention(str(speechlike_wav), "base")
    assert result["attention"] and np.isfinite(np.asarray(result["attention"][0])).all()
    assert bundle.model.config._attn_implementation == "sdpa"

    result = mls.transcribe_whisper_with_timestamps(str(speechlike_wav), "base")
    assert "chunks" in result
    assert bundle.model.config._attn_implementation == "sdpa"


async def test_upload_rejects_unreadable_audio_and_keeps_nothing(client):
    before = set(UPLOAD_DIR.iterdir())
    await client.get("/session")
    resp = await client.post(
        "/upload",
        files={"file": ("clip.wav", b"fake audio data", "audio/wav")},
        data={"model": "wav2vec2"},
    )
    assert resp.status_code == 400
    assert set(UPLOAD_DIR.iterdir()) == before
    assert (await client.get("/upload/list")).json()["files"] == []
