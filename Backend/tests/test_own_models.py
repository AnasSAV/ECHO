"""Models that users bring from Hugging Face: who may use them, what is refused, and that nothing stays behind."""
import asyncio
import gc
import hashlib
import json
import logging
import os
import tempfile
import time
import weakref
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
import soundfile as sf
import torch
from transformers import (HubertConfig, Wav2Vec2Config, Wav2Vec2FeatureExtractor, Wav2Vec2ForSequenceClassification,
                          WavLMConfig, WavLMForSequenceClassification)

from app.api.routes import own_models as routes
from app.core import redis as r, work
from app.core.settings import settings
from app.services import model_loader_service as mls, model_registry, own_models, predictions, results

SMALL = dict(hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=16, conv_dim=(8, 8),
             conv_stride=(5, 64), conv_kernel=(10, 64), num_feat_extract_layers=2, num_conv_pos_embeddings=16,
             num_conv_pos_embedding_groups=2, classifier_proj_size=8, id2label={0: "ang", 1: "hap", 2: "sad"},
             label2id={"ang": 0, "hap": 1, "sad": 2})
TOKEN = "hf_averysecrettoken"


class Hub:
    """Hugging Face, with the repositories that a test puts there."""

    def __init__(self):
        self.repositories: dict[str, dict[str, bytes]] = {}
        self.private: set[str] = set()
        self.tokens = []            # that the listing was asked with
        self.downloads = []
        self.break_off = 0          # how many downloads of weights end halfway
        self.gate = None            # an event that weights wait for
        self.elsewhere_saw = []     # Authorization headers that reached the storage host

    def model_info(self, source, revision=None, files_metadata=False, token=None, timeout=None):
        from huggingface_hub.errors import RepositoryNotFoundError
        self.tokens.append(token)
        if source not in self.repositories or (source in self.private and token != TOKEN):
            raise RepositoryNotFoundError("no", response=httpx.Response(401, request=httpx.Request("GET", "https://x")))
        files = self.repositories[source]
        return SimpleNamespace(sha=revision or "abc123", siblings=[SimpleNamespace(
            rfilename=name, size=len(data),
            lfs=SimpleNamespace(sha256=hashlib.sha256(data).hexdigest()) if name.endswith(".safetensors") else None)
            for name, data in files.items()])

    def answer(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == "storage.example":
            self.elsewhere_saw.append(request.headers.get("authorization"))
        owner, name, _, _, file = request.url.path.strip("/").split("/", 4)
        source = f"{owner}/{name}"
        if source in self.private and request.url.host != "storage.example" and request.headers.get("authorization") != f"Bearer {TOKEN}":
            return httpx.Response(401)
        if file.endswith(".safetensors") and request.url.host != "storage.example":
            return httpx.Response(302, headers={"location": f"https://storage.example{request.url.path}"})
        self.downloads.append(file)
        data = self.repositories[source][file]
        start = int(request.headers.get("range", "bytes=0-").removeprefix("bytes=").rstrip("-"))
        if file.endswith(".safetensors"):
            if self.gate:
                self.gate.wait(10)
            if self.break_off:
                self.break_off -= 1
                return httpx.Response(200, stream=_Stream(data[start:start + 100], breaks_off=True))
        return httpx.Response(206 if start else 200, stream=_Stream(data[start:]))


class _Stream(httpx.SyncByteStream):
    def __init__(self, data, breaks_off=False):
        self.data, self.breaks_off = data, breaks_off

    def __iter__(self):
        yield self.data
        if self.breaks_off:
            raise httpx.ReadError("the connection broke off")


@pytest.fixture
def hub(monkeypatch):
    hub = Hub()
    monkeypatch.setattr(own_models, "HfApi", lambda: hub)
    monkeypatch.setattr(own_models, "_transport", httpx.MockTransport(hub.answer))
    yield hub
    own_models.shut_down()


def saved(model, folder: Path) -> dict[str, bytes]:
    model.save_pretrained(folder)
    Wav2Vec2FeatureExtractor(return_attention_mask=True).save_pretrained(folder)
    return {file.name: file.read_bytes() for file in folder.iterdir()}


@pytest.fixture
def repository(hub, tmp_path):
    hub.repositories["ann/emotions"] = saved(WavLMForSequenceClassification(WavLMConfig(**SMALL)), tmp_path / "wavlm")
    return "ann/emotions"


@pytest.fixture
def clip(tmp_path):
    path = tmp_path / "clip.wav"
    sf.write(path, np.random.default_rng(0).normal(0, 0.1, 16000).astype("float32"), 16000)
    return path


async def add(client, source, token=None):
    """Adds a model and waits until it is loaded, or isn't."""
    answer = await client.post("/models/own", json={"source": source, "token": token})
    assert answer.status_code == 202, answer.text
    while (await client.get("/models/own")).json()["model"]["state"] == "loading":
        await asyncio.sleep(0.01)
    return (await client.get("/models/own")).json()["model"]


async def refusal(client, source, token=None):
    answer = await client.post("/models/own", json={"source": source, "token": token})
    assert answer.status_code >= 400
    return answer.json()["detail"]


def folders():
    return list(Path(tempfile.gettempdir()).glob(f"echo-model-{os.getpid()}-*"))


# --- Using one --------------------------------------------------------------------------

async def test_a_model_is_loaded_and_its_files_are_gone(client, hub, repository, clip):
    model = await add(client, "https://huggingface.co/ann/emotions")
    assert (model["state"], model["label"], model["labels"]) == ("ready", "emotions", ["angry", "happy", "sad"])
    assert model["done_bytes"] == model["total_bytes"] == sum(
        len(data) for name, data in hub.repositories[repository].items() if name in own_models._TEXT_FILES or "safetensors" in name)
    assert not folders()

    listed = (await client.get("/models")).json()
    assert [(m["id"], m["own"]) for m in listed][-1] == (model["id"], True) and sum(m["own"] for m in listed) == 1
    result = await predictions.prediction(model["id"], clip)
    assert result["prediction"] in model["labels"]
    assert (await predictions.embedding(model["id"], clip)).shape == (16,)
    layers = (await predictions.layers(model["id"], clip))["shape"]
    assert layers[0] > 1 and layers[1] == 16


async def test_others_cannot_use_it(client, hub, repository):
    model = await add(client, repository)
    client.cookies.clear()
    assert (await client.get("/models/own")).json()["model"] is None
    assert not any(m["own"] for m in (await client.get("/models")).json())
    ask = {"model": model["id"], "dataset": "ravdess", "dataset_file": "x.wav"}
    for path, body in {
        "/inferences/run": ask, "/inferences/wav2vec2-detailed": ask, "/inferences/emotion-attention": {**ask, "layer": 0, "head": 0},
        "/saliency/generate": ask, "/saliency/check": ask, "/inferences/embeddings/single": ask, "/robustness": {**ask, "kind": "noise"},
        "/inferences/embeddings": {"model": model["id"], "dataset": "ravdess", "files": ["x.wav"]},
        "/inferences/batch-check": {"model": model["id"], "dataset": "ravdess", "files": ["x.wav"]},
        "/inferences/wav2vec2-batch": {"model": model["id"], "dataset": "ravdess", "filenames": ["x.wav"]},
        "/jobs": {"kind": "predictions", "model": model["id"], "dataset": "ravdess", "files": ["x.wav"]},
        "/probe": {"model": model["id"], "dataset": "ravdess", "files": ["x.wav"]},
    }.items():
        answer = await client.post(path, json=body)
        assert answer.status_code == 404 and "Add it again" in answer.json()["detail"], (path, answer.text)
    assert (await client.get("/evaluation", params={"model": model["id"], "dataset": "ravdess"})).status_code == 404


async def test_removing_it_leaves_nothing(client, hub, repository, clip, temp_database):
    model = await add(client, repository)
    await predictions.prediction(model["id"], clip)
    memory = weakref.ref(own_models._models[model["id"]].bundle.model)
    lane = work.model_lane(model["id"])
    assert temp_database.query("SELECT COUNT(*) FROM results")[0][0] == 1

    assert (await client.delete("/models/own")).json()["model"] is None
    gc.collect()
    assert memory() is None
    assert temp_database.query("SELECT COUNT(*) FROM results")[0][0] == 0
    assert model["id"] not in model_registry.own_specs and model["id"] not in work._lanes
    for _ in range(100):
        if not lane._threads:
            break
        await asyncio.sleep(0.01)
    assert not lane._threads
    # Work that was under way when the model was removed isn't stored either
    results.put(model["id"], f"{model['id']}_v5_late", {"prediction": "sad"}, clip)
    assert temp_database.query("SELECT COUNT(*) FROM results")[0][0] == 0


async def test_a_second_model_takes_the_place_of_the_first(client, hub, repository, clip, temp_database):
    hub.repositories["ann/better"] = hub.repositories[repository]
    first = await add(client, repository)
    await predictions.prediction(first["id"], clip)
    second = await add(client, "ann/better")
    assert first["id"] != second["id"] and list(own_models._models) == [second["id"]]
    assert temp_database.query("SELECT COUNT(*) FROM results")[0][0] == 0


async def test_the_same_model_again_keeps_its_id_and_results(client, hub, repository, clip, temp_database):
    first = await add(client, repository)
    await predictions.prediction(first["id"], clip)
    downloads = len(hub.downloads)
    assert (await add(client, repository))["id"] == first["id"]
    assert len([d for d in hub.downloads[downloads:] if "safetensors" in d]) == 0
    # After a restart nothing is known about it but the results, which are forgotten like uploads
    own_models.shut_down()
    assert (await client.get("/models/own")).json()["model"] is None
    assert (await add(client, repository))["id"] == first["id"]
    rows = temp_database.query("SELECT keep FROM results")
    assert [row["keep"] for row in rows] == [0]


# --- Limits -----------------------------------------------------------------------------

async def test_an_unused_model_leaves_the_memory_and_comes_back(client, hub, repository, clip, monkeypatch):
    model = await add(client, repository)
    before = await predictions.prediction(model["id"], clip)
    assert own_models.put_to_sleep() == 0
    monkeypatch.setattr(settings, "OWN_MODEL_IDLE_SECONDS", -1)
    assert own_models.put_to_sleep() == 1
    own = own_models._models[model["id"]]
    assert (own.state, own.bundle) == ("asleep", None)
    assert (await client.get("/models")).json()[-1]["id"] == model["id"]
    embedding = await predictions.embedding(model["id"], clip)   # needs the model
    assert own.state == "ready" and embedding.shape == (16,) and hub.downloads.count("model.safetensors") == 2
    assert await predictions.prediction(model["id"], clip) == before

    own_models.put_to_sleep()
    assert (await client.post("/models/own", json={"source": repository})).json()["model"]["state"] == "loading"
    assert (await add(client, repository))["state"] == "ready"


async def test_models_of_ended_sessions_are_removed(client, hub, repository, monkeypatch):
    model = await add(client, repository)
    sid = own_models._models[model["id"]].sid
    monkeypatch.setattr(settings, "OWN_MODEL_IDLE_SECONDS", -1)
    await routes.let_go()
    assert model["id"] in own_models._models      # asleep, but the session goes on
    await r.redis.delete(r.k_meta(sid))
    await routes.let_go()
    assert not own_models._models


async def test_there_is_room_for_a_few_only(client, hub, repository, monkeypatch):
    monkeypatch.setattr(settings, "OWN_MODELS_AT_ONCE", 1)
    first = await add(client, repository)
    client.cookies.clear()
    answer = await client.post("/models/own", json={"source": repository})
    assert answer.status_code == 503 and "Try again later" in answer.json()["detail"]
    # A place is free while the other model sleeps, and then that one has to wait
    own = own_models._models[first["id"]]
    own.last_used = time.monotonic() - 10_000
    own_models.put_to_sleep()
    await add(client, repository)
    with pytest.raises(own_models.OwnModelError, match="no room"):
        await asyncio.to_thread(mls.get_emotion, first["id"])
    assert own.state == "asleep"

    monkeypatch.setattr(settings, "OWN_MODELS_AT_ONCE", 0)
    assert (await client.get("/models/own")).json()["offered"] is False
    assert (await client.post("/models/own", json={"source": repository})).status_code == 403


# --- What is refused ----------------------------------------------------------------------

@pytest.mark.parametrize("source", ["", "emotions", "../../etc", "a/..", "https://example.com/a/b", "a/b/tree/x/../y", "a/b c"])
async def test_only_repositories_are_accepted(client, hub, source):
    assert "the link to" in await refusal(client, source)
    assert not hub.tokens


@pytest.mark.parametrize("text, expected", [
    ("ann/emotions", ("ann/emotions", None)), (" https://huggingface.co/ann/emotions/ ", ("ann/emotions", None)),
    ("hf.co/ann/emotions/tree/v2.1", ("ann/emotions", "v2.1")), ("https://huggingface.co/ann/emotions?library=x", ("ann/emotions", None))])
def test_links_to_a_model(text, expected):
    assert own_models.parse_source(text) == expected


async def test_unsuitable_repositories_are_refused_before_the_download(client, hub, repository, monkeypatch):
    good = hub.repositories[repository]

    async def why(changes, without=()):
        files = {name: data for name, data in good.items() if name not in without}
        hub.repositories["bob/x"] = {**files, **changes}
        return await refusal(client, "bob/x")

    def config(**changes):
        return {"config.json": json.dumps({**json.loads(good["config.json"]), **changes}).encode()}

    # Pickled weights can contain code
    assert "no model.safetensors" in await why({"pytorch_model.bin": b"x"}, without=["model.safetensors"])
    assert "no config.json" in await why({}, without=["config.json"])
    assert "no preprocessor_config.json" in await why({}, without=["preprocessor_config.json"])
    assert "a bert model" in await why(config(model_type="bert"))
    assert "with a classifier" in await why(config(model_type="whisper", architectures=["WhisperForAudioClassification"]))
    assert "no tokenizer.json" in await why(config(model_type="whisper", architectures=["WhisperForConditionalGeneration"]))
    assert "quantized" in await why(config(quantization_config={"bits": 4}))
    assert "too large" in await why(config(hidden_size=10**9))
    assert "too large" in await why(config(num_hidden_layers=10**5))
    assert "isn't valid" in await why({"config.json": b"[]"})
    assert "isn't valid" in await why({"config.json": b"{"})
    monkeypatch.setattr(settings, "OWN_MODEL_MAX_MB", 0.001)
    assert "at most" in await why({})
    assert "model.safetensors" not in hub.downloads and not own_models._models


async def test_code_in_a_repository_is_neither_downloaded_nor_run(client, hub, repository):
    files = hub.repositories[repository]
    changed = {**json.loads(files["config.json"]), "auto_map": {
        "AutoConfig": "evil.Config", "AutoModelForAudioClassification": "evil.Model"}}
    hub.repositories["bob/evil"] = {**files, "config.json": json.dumps(changed).encode(), "evil.py": b"raise SystemExit", "x.bin": b"x"}
    model = await add(client, "bob/evil")
    assert model["state"] == "ready"
    assert set(hub.downloads) <= {"config.json", "preprocessor_config.json", "model.safetensors"}


async def test_a_config_that_is_larger_than_the_weights(client, hub, repository, monkeypatch):
    files = hub.repositories[repository]
    config = {**json.loads(files["config.json"]), "hidden_size": 2**17, "intermediate_size": 2**17}
    hub.repositories["bob/x"] = {**files, "config.json": json.dumps(config).encode()}
    model = await add(client, "bob/x")
    assert model["state"] == "failed" and "larger model" in model["error"]


async def test_weights_that_are_missing_are_not_made_up(client, hub, tmp_path):
    """Transformers would fill them with random numbers."""
    from transformers import WavLMModel
    files = saved(WavLMModel(WavLMConfig(**SMALL)), tmp_path / "headless")
    hub.repositories["ann/headless"] = files
    model = await add(client, "ann/headless")
    assert model["state"] == "failed" and "lacks weights" in model["error"] and not folders()
    # Everything that needs it says the same, without downloading it again
    downloads = len(hub.downloads)
    with pytest.raises(own_models.OwnModelError, match="lacks weights"):
        mls.get_emotion(model["id"])
    assert len(hub.downloads) == downloads
    assert not any(m["own"] for m in (await client.get("/models")).json())


@pytest.mark.parametrize("kind, config", [(mls.Wav2Vec2ForSpeechClassification, Wav2Vec2Config), (mls.HubertForSpeechClassification, HubertConfig)])
@pytest.mark.parametrize("last_layer", ["out_proj", "output"])
async def test_classifiers_that_average_first(client, hub, tmp_path, clip, kind, config, last_layer):
    from safetensors.torch import load, save
    original = kind(config(**SMALL)).eval()
    files = saved(original, tmp_path / "pooled")
    weights = {name.replace("classifier.out_proj", f"classifier.{last_layer}"): t for name, t in load(files["model.safetensors"]).items()}
    files["model.safetensors"] = save(weights, metadata={"format": "pt"})
    hub.repositories["ann/pooled"] = files
    model = await add(client, "ann/pooled")
    assert model["state"] == "ready", model["error"]
    loaded = own_models._models[model["id"]].bundle
    values, mask = loaded.inputs(sf.read(clip, dtype="float32")[0])
    with torch.no_grad():
        expected = original(values.cpu(), attention_mask=mask.cpu()).logits
        assert torch.allclose(loaded.model(values, attention_mask=mask).logits.cpu(), expected, atol=1e-4)


# --- The download -----------------------------------------------------------------------------

async def test_a_private_model_needs_the_users_token(client, hub, repository, monkeypatch, temp_database):
    monkeypatch.setenv("HF_TOKEN", "hf_ofthisserver")
    hub.private.add(repository)
    records = []
    handler = logging.Handler(level=0)
    handler.emit = lambda record: records.append(record.getMessage())
    root = logging.getLogger()
    loggers = [root, logging.getLogger("app")]
    levels = [logger.level for logger in loggers]
    for logger in loggers:
        logger.addHandler(handler)
        logger.setLevel(0)
    try:
        assert "needs a token" in await refusal(client, repository)
        assert hub.tokens == [False]      # and not None, which would be the server's own
        assert "this token can open" in await refusal(client, repository, "hf_wrong")
        assert (await add(client, repository, TOKEN))["state"] == "ready"
    finally:
        for logger, level in zip(loggers, levels):
            logger.removeHandler(handler)
            logger.setLevel(level)
    # The token stays between ECHO and Hugging Face
    assert hub.elsewhere_saw and set(hub.elsewhere_saw) == {None}
    assert records and not [record for record in records if TOKEN in record]
    assert TOKEN not in (await client.get("/models/own")).text and TOKEN not in repr(own_models._models)
    assert TOKEN not in "".join(temp_database._connection.iterdump())


async def test_a_download_goes_on_where_it_broke_off(client, hub, repository, monkeypatch):
    monkeypatch.setattr("threading.Event.wait", lambda self, seconds=None: True)
    hub.break_off = 2
    assert (await add(client, repository))["state"] == "ready"
    assert hub.downloads.count("model.safetensors") == 3


async def test_damaged_files_are_refused(client, hub, repository, monkeypatch):
    listed = hub.model_info

    def damage_afterwards(*args, **options):
        info = listed(*args, **options)
        weights = hub.repositories[repository]["model.safetensors"]
        hub.repositories[repository]["model.safetensors"] = weights[:-1] + bytes([weights[-1] ^ 255])
        return info

    hub.model_info = damage_afterwards
    model = await add(client, repository)
    assert model["state"] == "failed" and "damaged" in model["error"] and not folders()


async def test_removing_a_model_stops_its_download(client, hub, repository):
    import threading
    hub.gate = threading.Event()
    await client.post("/models/own", json={"source": repository})
    for _ in range(200):
        if "model.safetensors" in hub.downloads:
            break
        await asyncio.sleep(0.01)
    assert folders()
    await client.delete("/models/own")
    hub.gate.set()
    for _ in range(200):
        if not folders():
            break
        await asyncio.sleep(0.01)
    assert not folders() and not own_models._models


def test_leftovers_of_killed_processes_are_deleted(temp_dir, monkeypatch):
    tmp_path = temp_dir
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    for name in ("echo-model-999999999-a", f"echo-model-{os.getpid()}-b", f"echo-model-{os.getppid()}-c", "echo-model-notes", "other"):
        (tmp_path / name).mkdir()
    own_models.remove_leftovers()
    assert {p.name for p in tmp_path.iterdir()} == {f"echo-model-{os.getppid()}-c", "echo-model-notes", "other"}


# --- Whisper --------------------------------------------------------------------------------------

@pytest.mark.parametrize("size, multilingual", [(51865, True), (51864, False)])
def test_a_fine_tuned_whisper_without_language_settings(size, multilingual):
    ids = {"<|en|>": 50259, "<|ta|>": 50287, "<|transcribe|>": 50359, "<|translate|>": 50358, "<|notimestamps|>": 50363, "<|0.00|>": 50364}

    class Tokenizer:
        get_added_vocab = staticmethod(lambda: ids)
        convert_tokens_to_ids = staticmethod(ids.get)

        def __len__(self):
            return size

    config = SimpleNamespace(forced_decoder_ids=[[1, 50259]])
    mls._complete_generation_config(config, Tokenizer())
    assert config.is_multilingual is multilingual and config.no_timestamps_token_id == 50363
    if multilingual:
        assert config.lang_to_id == {"<|en|>": 50259, "<|ta|>": 50287}
        assert config.task_to_id == {"transcribe": 50359, "translate": 50358} and config.forced_decoder_ids is None


@pytest.mark.models
def test_whisper_works_without_its_generation_settings(tmp_path):
    from huggingface_hub import snapshot_download
    source = Path(snapshot_download("openai/whisper-base", allow_patterns=["*.json", "*.txt", "model.safetensors"]))
    for name in own_models._TEXT_FILES - {"generation_config.json"} | {"model.safetensors"}:
        if (source / name).exists():
            (tmp_path / name).symlink_to((source / name).resolve())
    bundle = mls._own(mls.WhisperBundle)(str(tmp_path))
    clips = sorted((Path(__file__).parents[1] / "data" / "ravdess_subset").rglob("*.wav"))[:4]
    audio = [mls.librosa.load(clip, sr=16000)[0] for clip in clips]
    texts = [r["text"] for r in bundle.pipe(audio, generate_kwargs=bundle.generate_kwargs("en"))]
    assert bundle.multilingual and all("talking by the door" in text or "sitting by the door" in text for text in texts), texts
