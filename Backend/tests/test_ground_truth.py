"""Endpoints that compare predictions with dataset ground truth (no model or dataset needed)."""
import pytest

from app.api.routes import emotions, inferences, transcripts


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    """Tiny stand-ins for the two bundled datasets."""
    cv, rav = tmp_path / "common_voice_valid_dev", tmp_path / "ravdess_subset"
    cv.mkdir(); rav.mkdir()
    (cv / "a.mp3").write_bytes(b"cv")
    (rav / "b.wav").write_bytes(b"rav")
    (cv / "common_voice_valid_data_metadata.csv").write_text("filename,text\ncv-valid-dev/a.mp3,hello there world\n")
    (rav / "ravdess_subset_metadata.csv").write_text("filename,emotion\nb.wav,happy\n")

    def resolve(dataset, name, session_id=None):
        path = (rav if dataset == "ravdess" else cv) / name
        if not path.exists():
            raise FileNotFoundError(name)
        return path

    for mod in (transcripts, emotions, inferences):
        monkeypatch.setattr(mod, "resolve_file", resolve)
    for mod in (transcripts, emotions):
        monkeypatch.setattr(mod, "DATA_DIR", tmp_path)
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
    resp = await _accuracy(client, "custom:mine", "a.mp3")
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
