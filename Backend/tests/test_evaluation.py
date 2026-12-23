"""Dataset results, robustness curves, checks of explanations, dataset labels and extra models."""
import io
import wave

import numpy as np
import pytest
import torch

from app.services import predictions
from app.core.settings import settings
from app.services import custom_dataset_service, dataset_service, evaluation, explanation_check as ec, metrics
from app.services import model_registry, robustness as rb
from app.services import saliency_service as sal
from app.services.ground_truth import GroundTruth

SR = 16000


def wav(seconds=1.0, frequency=300):
    samples = (8000 * np.sin(np.arange(int(seconds * SR)) * 2 * np.pi * frequency / SR)).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(samples.tobytes())
    return buffer.getvalue()


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    """A built-in dataset of three clips with transcripts and emotions."""
    rows = ["filename,text,emotion"]
    for i, (text, emotion) in enumerate([("red green blue black", "angry"), ("five trees", "calm"), ("seven", "happy")]):
        (tmp_path / f"{i}.wav").write_bytes(wav(1 + i / 10))
        rows.append(f"clips/{i}.wav,{text},{emotion}")
    (tmp_path / "m.csv").write_text("\n".join(rows))
    monkeypatch.setitem(dataset_service.DATASET_BASE_DIRS, "crema-d", tmp_path)
    monkeypatch.setitem(dataset_service.DATASET_PATHS, "crema-d", tmp_path / "m.csv")
    return tmp_path


# --- Transcript comparison ------------------------------------------------------------

def test_words_are_aligned():
    assert metrics.align_words("the cat sat on mat".split(), "the big cat sits on a mat".split()) == [
        ("equal", "the", "the"), ("missing", "big", None), ("equal", "cat", "cat"), ("wrong", "sits", "sat"),
        ("equal", "on", "on"), ("missing", "a", None), ("equal", "mat", "mat")]
    assert metrics.align_words(["a", "b"], []) == [("extra", None, "a"), ("extra", None, "b")]


def test_alignment_is_as_cheap_as_the_edit_distance():
    rng = np.random.default_rng(1)
    for _ in range(200):
        a, b = (rng.integers(0, 4, rng.integers(0, 9)).tolist() for _ in range(2))
        steps = metrics.align_words(a, b)
        assert sum(kind != "equal" for kind, _, _ in steps) == metrics.edit_distance(a, b)
        assert [p for _, _, p in steps if p is not None] == a
        assert [r for _, r, _ in steps if r is not None] == b


# --- Dataset results ------------------------------------------------------------------

def _transcript(name, predicted, reference):
    return evaluation.Prediction(name, {"prediction": predicted}, GroundTruth(transcript=reference))


def test_overall_error_rate_counts_every_word_once():
    result = evaluation.evaluate_transcripts([
        _transcript("long", "a b c d e f g h", "a b c d e f g h"), _transcript("short", "x", "y"),
        _transcript("extra", "one more", "one")])
    assert result["word_error_rate"] == pytest.approx(2 / 10)
    assert (result["wrong_words"], result["missing_words"], result["extra_words"]) == (1, 0, 1)
    assert result["files"][-1]["filename"] == "long"
    assert result["exact_match_rate"] == pytest.approx(1 / 3)


def _emotion(name, predicted, label, confidence=0.6):
    others = {e: (1 - confidence) / 2 for e in ("angry", "happy", "fear") if e != predicted}
    details = {"predicted_emotion": predicted, "confidence": confidence, "probabilities": {predicted: confidence, **others}}
    return evaluation.Prediction(name, {"prediction": predicted, "details": details}, GroundTruth(emotion=label))


def test_emotion_results():
    result = evaluation.evaluate_emotions([
        _emotion("a", "angry", "angry"), _emotion("b", "angry", "angry"), _emotion("c", "angry", "happy", 0.9),
        _emotion("d", "happy", "fearful", 0.5), _emotion("e", "angry", "calm")])
    assert result["accuracy"] == pytest.approx(0.5)
    assert result["balanced_accuracy"] == pytest.approx(1 / 3)
    assert result["unknown_labels"] == 1
    labels = result["labels"]
    assert result["confusion"][labels.index("happy")][labels.index("angry")] == 1
    assert sum(map(sum, result["confusion"])) == 4
    assert [f["filename"] for f in result["files"][:2]] == ["c", "d"]  # the most confident mistake first


async def test_evaluation_uses_only_predictions_already_made(client, dataset, monkeypatch):
    calls = []

    def transcribe(path):
        calls.append(path)
        return "red green blue white"

    monkeypatch.setitem(predictions.MODEL_FUNCTIONS, "whisper-base", transcribe)
    url = "/evaluation?model=whisper-base&dataset=crema-d"
    body = (await client.get(url)).json()
    assert (body["labelled_files"], body["predicted_files"], body["files"], body["scores"], calls) == (3, 0, [], None, [])

    await client.post("/inferences/run", json={"model": "whisper-base", "dataset": "crema-d", "dataset_file": "0.wav"})
    body = (await client.get(url)).json()
    assert (body["predicted_files"], len(calls)) == (1, 1)
    assert body["scores"]["word_error_rate"] == pytest.approx(0.25)
    assert body["files"][0]["filename"] == "0.wav"


async def test_evaluation_of_emotions(client, dataset, monkeypatch):
    monkeypatch.setitem(predictions.MODEL_FUNCTIONS, "wav2vec2", lambda path: _emotion("", "angry", None).payload["details"])
    for i in range(3):
        await client.post("/inferences/run", json={"model": "wav2vec2", "dataset": "crema-d", "dataset_file": f"{i}.wav"})
    body = (await client.get("/evaluation?model=wav2vec2&dataset=crema-d")).json()
    assert (body["scores"]["accuracy"], body["unknown_labels"], body["dataset_in_training"]) == (0.5, 1, False)


@pytest.mark.parametrize("query, status", [
    ("model=whisper-base&dataset=nope", 404), ("model=nope&dataset=crema-d", 400), ("model=whisper-base&dataset=custom:x", 200)])
async def test_evaluation_of_unknown_things(client, dataset, query, status):
    assert (await client.get(f"/evaluation?{query}")).status_code == status


# --- Robustness -----------------------------------------------------------------------

@pytest.fixture
def listening_model(monkeypatch):
    """A "model" that hears its words only when the clip is about as loud and long as the original."""
    def transcribe(model, clips, language):
        return [" ".join("red green blue black".split()[: 4 - int(abs(len(c) - SR) > 100)]) for c in clips]
    monkeypatch.setattr(rb, "transcribe_audio", transcribe)


async def test_robustness_compares_with_the_reference(client, dataset, listening_model):
    ask = {"model": "whisper-base", "dataset": "crema-d", "dataset_file": "0.wav"}
    body = (await client.post("/robustness", json={**ask, "kind": "speed"})).json()
    assert body["reference"] == "red green blue black" and body["reference_is_label"]
    errors = {p["level"]: p["errors"] for p in body["points"]}
    assert errors == {0.5: 1, 0.75: 1, None: 0, 1.25: 1, 1.5: 1, 2.0: 1}
    assert (await client.post("/robustness", json={**ask, "kind": "echo"})).status_code == 422


def test_robustness_without_a_reference_uses_the_unchanged_clip(dataset, listening_model):
    result = rb.robustness(str(dataset / "0.wav"), "whisper-base", "noise", GroundTruth())
    assert not result["reference_is_label"]
    assert {p["errors"] for p in result["points"]} == {0}


def test_noise_is_the_same_on_every_run():
    audio = torch.sin(torch.arange(SR) / 10)[None]
    a, b = (rb._changed(audio, "noise", 10, 7) for _ in range(2))
    assert torch.equal(a, b)
    assert not torch.equal(a, rb._changed(audio, "noise", 10, 8))


# --- Checks of explanations -----------------------------------------------------------

@pytest.mark.parametrize("importance, verdict", [
    (lambda w: w, "holds"), (lambda w: -w, "fails"), (lambda w: np.roll(w, 16), "fails")])
def test_check_tells_good_explanations_from_bad_ones(monkeypatch, importance, verdict):
    """The score depends on the first quarter of the clip only."""
    weights = np.zeros(ec.SLICES)
    weights[:8] = 1 / 8
    per_step = torch.from_numpy(np.repeat(weights, 10)).float() / 10
    x = sal.Explained(inputs=torch.ones(1, 320), baseline=torch.zeros(1, 320), score=lambda b: (b * per_step).sum(-1),
                      layer=None, fps=100, layer_fps=50, duration=3.2, segments=[])
    monkeypatch.setitem(sal._METHODS, "test", lambda _: (np.repeat(importance(weights), 10), 100))
    result = ec._check(x, "test", lambda removals: ec._scores(x, removals))
    assert result["verdict"] == verdict
    assert result["important"][0] == pytest.approx(1)


def test_check_admits_when_nothing_matters():
    assert ec._verdict(0.005, 0.001) == "unclear"
    assert ec._verdict(0.10, 0.09) == "weak"


# --- Labels for custom datasets -------------------------------------------------------

@pytest.mark.parametrize("table, expected", [
    ("filename,text\nA.wav,hello\n", {"a.wav": {"text": "hello"}}),
    ("\ufeffFile;Emotion;Speaker\ndir/b.wav;Happy;7\n", {"b.wav": {"emotion": "Happy", "speaker": "7"}}),
    ('filename,text,duration\na.wav,"yes, really",99\n', {"a.wav": {"text": "yes, really"}}),
    ("filename,text\na.wav\n", {"a.wav": {}}),
])
def test_label_files_are_read(table, expected):
    assert custom_dataset_service.parse_labels(table.encode()) == expected


@pytest.mark.parametrize("table", [b"", b"text\nhello\n", b"filename,speaker\na.wav,1\n", b"\xff\xfe\x00"])
def test_unusable_label_files_are_refused(table):
    with pytest.raises(ValueError):
        custom_dataset_service.parse_labels(table)


async def test_labels_make_a_custom_dataset_measurable(client, monkeypatch):
    monkeypatch.setitem(predictions.MODEL_FUNCTIONS, "whisper-base", lambda path: "hello word")
    await client.post("/upload/dataset/create", data={"dataset_name": "mine"})
    files = [("files", (name, wav(1 + i / 10), "audio/wav")) for i, name in enumerate(("a b.wav", "c.wav"))]
    await client.post("/upload/dataset/mine/files", files=files)

    labels = {"file": ("labels.csv", "filename,text,actor\na b.wav,hello world,3\nz.wav,nothing,1\n", "text/csv")}
    body = (await client.post("/upload/dataset/mine/labels", files=labels)).json()
    assert (body["labelled_files"], body["total_files"], body["unmatched_rows"]) == (1, 2, ["z.wav"])

    rows = (await client.get("/custom:mine/metadata")).json()
    row = next(r for r in rows if r.get("text"))
    assert (row["text"], row["actor"], row["duration"]) == ("hello world", "3", "1.0")

    ask = {"model": "whisper-base", "dataset": "custom:mine", "dataset_file": row["filename"]}
    result = (await client.post("/inferences/whisper-accuracy", json=ask)).json()
    assert result["word_error_rate"] == pytest.approx(0.5)
    assert [d["kind"] for d in result["diff"]] == ["equal", "wrong"]
    assert (await client.get("/evaluation?model=whisper-base&dataset=custom:mine")).json()["labelled_files"] == 1


async def test_labels_of_another_session_cannot_be_changed(client):
    await client.post("/upload/dataset/create", data={"dataset_name": "mine"})
    client.cookies.clear()
    labels = {"file": ("labels.csv", "filename,text\na.wav,hello\n", "text/csv")}
    assert (await client.post("/upload/dataset/mine/labels", files=labels)).status_code == 404


# --- Models ---------------------------------------------------------------------------

def test_extra_models_are_added(monkeypatch):
    monkeypatch.setattr(settings, "EXTRA_MODELS", "transcription:openai/whisper-small, emotion:superb/hubert-base-superb-er")
    models = model_registry.all_models()
    assert list(models)[:4] == ["whisper-base", "whisper-large", "wavlm", "wav2vec2"]
    assert models["whisper-small"].source == "openai/whisper-small"
    assert models["hubert-base-superb-er"].temperature is None
    with pytest.raises(ValueError):
        model_registry.get_model("hubert-base-superb-er", "transcription")


@pytest.mark.parametrize("text", ["openai/whisper-small", "speech:a/b", "emotion:../../etc", "emotion:x/wav2vec2"])
def test_wrong_extra_models_are_refused(monkeypatch, text):
    monkeypatch.setattr(settings, "EXTRA_MODELS", text)
    with pytest.raises(ValueError, match="EXTRA_MODELS"):
        model_registry.all_models()


async def test_models_are_listed(client):
    assert {(m["id"], m["task"]) for m in (await client.get("/models")).json()} >= {
        ("whisper-base", "transcription"), ("wav2vec2", "emotion")}


@pytest.mark.parametrize("path, body", [
    ("/inferences/run", {}), ("/inferences/wav2vec2-detailed", {}), ("/saliency/check", {}),
    ("/robustness", {"kind": "noise"}), ("/inferences/attention-pairs", {}), ("/inferences/emotion-attention", {}),
    ("/inferences/embeddings/single", {})])
async def test_unknown_models_are_refused_everywhere(client, dataset, path, body):
    r = await client.post(path, json={"model": "../x", "dataset": "crema-d", "dataset_file": "0.wav", **body})
    assert r.status_code == 400, r.text


@pytest.mark.models
def test_english_only_whisper_as_an_extra_model(monkeypatch, speechlike_wav):
    from app.services import whisper_analysis as wa
    from tests.test_accuracy import cv_clips
    monkeypatch.setattr(settings, "EXTRA_MODELS", "transcription:openai/whisper-tiny.en")
    clip = cv_clips(1)[0]
    analysis = wa.analyse_whisper(clip, "whisper-tiny.en")
    from app.services import model_loader_service as mls
    assert analysis.text == mls.transcribe_whisper("whisper-tiny.en", str(clip)).strip()
    assert analysis.words
    assert sal.generate_saliency(str(clip), "whisper-tiny.en")["segments"]


@pytest.mark.models
def test_check_on_the_real_models():
    from tests.test_accuracy import cv_clips
    results = [ec.check_explanation(str(clip), "whisper-base") for clip in cv_clips(4)]
    assert sum(r["verdict"] == "holds" for r in results) >= 3
    assert all(r["before"] != r["after"] for r in results)


@pytest.mark.models
def test_emotion_attention_adds_up(speechlike_wav):
    from app.services.emotion_attention import emotion_attention
    result = emotion_attention(str(speechlike_wav), "wav2vec2", None, 3)
    matrix = np.array(result["matrix"])
    assert matrix.shape == (len(result["times"]) - 1,) * 2
    np.testing.assert_allclose(matrix.sum(axis=1), 1, atol=1e-2)
    assert result["received"] == pytest.approx(matrix.mean(axis=0).tolist(), abs=1e-4)
    with pytest.raises(ValueError):
        emotion_attention(str(speechlike_wav), "wav2vec2", 24, 0)
