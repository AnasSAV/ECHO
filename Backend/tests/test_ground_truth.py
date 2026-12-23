"""Endpoints that compare predictions with dataset ground truth (no model or dataset needed)."""
import csv
import hashlib
import io
import wave
from pathlib import Path

import pytest

from app.api.routes import emotions, inferences
from app.services import dataset_service


def wav_bytes(seconds=0.2, rate=16000):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x01" * int(seconds * rate))
    return buffer.getvalue()


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    """Tiny stand-ins for the two bundled datasets."""
    cv, rav = tmp_path / "common_voice_valid_dev", tmp_path / "ravdess_subset"
    cv.mkdir(); rav.mkdir()
    (cv / "a.mp3").write_bytes(b"cv")
    (rav / "b.wav").write_bytes(b"rav")
    (cv / "common_voice_valid_data_metadata.csv").write_text("filename,text\ncv-valid-dev/a.mp3,hello there world\n")
    (rav / "ravdess_subset_metadata.csv").write_text("filename,emotion\nb.wav,happy\n")

    for name, folder, table in (("common-voice", cv, "common_voice_valid_data_metadata.csv"),
                                ("ravdess", rav, "ravdess_subset_metadata.csv")):
        monkeypatch.setitem(dataset_service.DATASET_BASE_DIRS, name, folder)
        monkeypatch.setitem(dataset_service.DATASET_PATHS, name, folder / table)
    monkeypatch.setitem(inferences.MODEL_FUNCTIONS, "whisper-base", lambda path: "hello world")


async def _accuracy(client, dataset, name):
    return await client.post("/inferences/whisper-accuracy",
                             json={"model": "whisper-base", "dataset": dataset, "dataset_file": name})


async def test_accuracy_uses_dataset_ground_truth(client, data_dir):
    resp = await _accuracy(client, "common-voice", "a.mp3")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["predicted_transcript"] == "hello world"
    assert body["ground_truth"] == "hello there world"
    assert body["word_error_rate"] == pytest.approx(1 / 3, abs=0.01)


async def test_accuracy_works_for_custom_datasets_without_ground_truth(client, data_dir):
    assert (await client.post("/upload/dataset/create", data={"dataset_name": "mine"})).status_code == 201
    resp = await client.post("/upload/dataset/mine/files", files={"files": ("a.wav", wav_bytes(), "audio/wav")})
    assert resp.status_code == 200, resp.text
    resp = await _accuracy(client, "custom:mine", "a.wav")
    assert resp.status_code == 200, resp.text
    assert resp.json()["predicted_transcript"] == "hello world"
    assert not resp.json()["ground_truth"]


async def test_accuracy_missing_file_is_404(client, data_dir):
    assert (await _accuracy(client, "common-voice", "missing.mp3")).status_code == 404


async def test_detailed_emotion_includes_ground_truth(client, data_dir, monkeypatch):
    monkeypatch.setattr(emotions, "predict_emotion_wave2vec",
                        lambda path: {"predicted_emotion": "sad", "probabilities": {"sad": 1.0}, "confidence": 1.0})
    resp = await client.post("/inferences/wav2vec2-detailed",
                             json={"dataset": "ravdess", "dataset_file": "b.wav", "include_attention": False})
    assert resp.status_code == 200, resp.text
    assert resp.json()["predicted_emotion"] == "sad"
    assert resp.json()["ground_truth_emotion"] == "happy"
    assert resp.json()["dataset_in_training"] is True


async def test_crema_d_has_transcripts_and_emotions(client, tmp_path, monkeypatch):
    """The model wasn't trained on CREMA-D, unlike RAVDESS, and the interface says so."""
    (tmp_path / "c.wav").write_bytes(b"crema")
    (tmp_path / "m.csv").write_text("filename,emotion,statement,duration\nc.wav,angry,The surface is slick,2.1\n")
    monkeypatch.setitem(dataset_service.DATASET_BASE_DIRS, "crema-d", tmp_path)
    monkeypatch.setitem(dataset_service.DATASET_PATHS, "crema-d", tmp_path / "m.csv")
    monkeypatch.setitem(inferences.MODEL_FUNCTIONS, "whisper-base", lambda path: "the surface is thick")
    monkeypatch.setattr(emotions, "predict_emotion_wave2vec",
                        lambda path: {"predicted_emotion": "angry", "probabilities": {"angry": 1.0}, "confidence": 1.0})

    assert (await _accuracy(client, "crema-d", "c.wav")).json()["word_error_rate"] == pytest.approx(0.25)
    body = (await client.post("/inferences/wav2vec2-detailed",
                              json={"dataset": "crema-d", "dataset_file": "c.wav", "include_attention": False})).json()
    assert (body["is_correct"], body["dataset_in_training"]) == (True, False)


def test_crema_d_subset_is_balanced():
    manifest = Path(__file__).resolve().parents[1] / "scripts" / "crema_d_subset.csv"
    rows = list(csv.DictReader(manifest.open()))
    assert len(rows) == len({r["filename"] for r in rows}) == 144
    groups = {(r["emotion"], r["statement"], r["gender"]) for r in rows}
    assert len(groups) == 6 * 12 * 2


async def test_crema_d_files_match_the_manifest(client):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    folder = dataset_service.DATASET_BASE_DIRS["crema-d"]
    if not folder.exists():
        pytest.skip("CREMA-D subset not present")
    for r in csv.DictReader((scripts / "crema_d_subset.csv").open()):
        assert hashlib.sha256((folder / r["filename"]).read_bytes()).hexdigest() == r["sha256"], r["filename"]
    assert len((await client.get("/crema-d/metadata")).json()) == 144
