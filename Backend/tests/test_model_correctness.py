"""
Regression tests for model output correctness: the emotion model loads its trained head,
attention is real or absent (never synthesised), and cached results follow file contents.
"""
import csv
import shutil
import uuid
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download

from app.api.routes.inferences import run_inference
from app.core.cache_keys import file_fingerprint
from app.core.security import UPLOAD_DIR
from app.services import model_loader_service as mls, results
from app.services.predictions import prediction_key

RAVDESS_DIR = Path(__file__).resolve().parents[1] / "data" / "ravdess_subset"


@pytest.fixture
def upload_files():
    created: list[Path] = []

    def make(audio: np.ndarray, sr: int = 16000) -> Path:
        path = UPLOAD_DIR / f"{uuid.uuid4()}.wav"
        sf.write(path, audio, sr)
        created.append(path)
        return path

    yield make
    for p in created:
        p.unlink(missing_ok=True)


def _tone(seconds=1.0, freq=220.0, sr=16000):
    t = np.linspace(0, seconds, int(seconds * sr), endpoint=False)
    return (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


# --- Emotion model -----------------------------------------------------------------

@pytest.mark.models
def test_emotion_head_uses_trained_checkpoint_weights():
    weights = torch.load(hf_hub_download(mls.EMOTION_MODEL_ID, "pytorch_model.bin"),
                         map_location="cpu", weights_only=True)
    head = mls.get_emotion().model.classifier
    for name in ["dense.weight", "dense.bias", "out_proj.weight", "out_proj.bias"]:
        expected = weights[f"classifier.{name}"]
        actual = head.get_parameter(name).detach().cpu().to(expected.dtype)
        assert torch.equal(actual, expected), f"classifier.{name} was not loaded from the checkpoint"


@pytest.mark.models
def test_emotion_prediction_is_deterministic_and_well_formed(upload_files):
    path = upload_files(_tone())
    a = mls.predict_emotion_wave2vec(str(path))
    b = mls.predict_emotion_wave2vec(str(path))
    assert a == b
    assert set(a["probabilities"]) == set(mls.get_emotion().model.config.id2label.values())
    assert sum(a["probabilities"].values()) == pytest.approx(1.0, abs=1e-4)
    assert a["confidence"] == pytest.approx(a["probabilities"][a["predicted_emotion"]])
    assert "attention" not in a


@pytest.mark.models
def test_emotion_attention_is_the_models_own(upload_files):
    # 1 s of audio is ~49 frames, under the 100-frame cap, so every row is complete
    path = upload_files(_tone(1.0))
    result = mls.predict_emotion_wave2vec(str(path), return_attention=True)
    att = np.array(result["attention"])
    cfg = mls.get_emotion().model.config
    assert att.shape[0] == cfg.num_hidden_layers
    assert att.shape[1] == min(cfg.num_attention_heads, mls._MAX_ATTENTION_HEADS)
    assert att.shape[2] == att.shape[3] <= mls._MAX_ATTENTION_FRAMES
    # Real softmax attention: each query row sums to 1
    np.testing.assert_allclose(att.sum(axis=-1), 1.0, atol=1e-3)


@pytest.mark.models
def test_emotion_attention_is_none_not_invented_when_model_returns_none(upload_files, monkeypatch):
    path = upload_files(_tone())
    real_forward = mls.get_emotion().model.forward

    def forward_without_attention(*args, **kwargs):
        out = real_forward(*args, **kwargs)
        out.attentions = None
        return out

    monkeypatch.setattr(mls.get_emotion().model, "forward", forward_without_attention)
    result = mls.predict_emotion_wave2vec(str(path), return_attention=True)
    assert result["attention"] is None
    assert result["predicted_emotion"] in mls.get_emotion().model.config.id2label.values()


def test_no_substitute_models_or_synthetic_patterns_in_source():
    source = Path(mls.__file__).read_text()
    for marker in ["jonatasgrosman/wav2vec2-large-xlsr-53-english", "facebook/wav2vec2-base-960h",
                   "structured attention patterns", "fill_diagonal_"]:
        assert marker not in source, f"{marker!r} should no longer be used to produce attention"


@pytest.mark.slow
@pytest.mark.skipif(not RAVDESS_DIR.exists(), reason="RAVDESS subset not present in Backend/data")
@pytest.mark.models
def test_emotion_accuracy_on_ravdess_subset():
    # 'calm' has no counterpart in the model's labels
    names = {"fearful": "fear", "surprised": "surprise"}
    rows = [r for r in csv.DictReader((RAVDESS_DIR / "ravdess_subset_metadata.csv").open())
            if r["emotion"] != "calm"]
    correct = sum(
        mls.predict_emotion_wave2vec(str(RAVDESS_DIR / r["filename"]))["predicted_emotion"]
        == names.get(r["emotion"], r["emotion"])
        for r in rows
    )
    # A randomly initialised head scores ~15-25% here; the trained head scores ~98%
    assert correct / len(rows) >= 0.9


# --- Content-based cache keys --------------------------------------------------------

def test_fingerprint_follows_content(tmp_path):
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    sf.write(a, _tone(0.2), 16000)
    shutil.copy(a, b)
    assert file_fingerprint(a) == file_fingerprint(b)
    sf.write(b, _tone(0.2, freq=440.0), 16000)
    assert file_fingerprint(a) != file_fingerprint(b)


@pytest.mark.models
async def test_inference_cache_is_keyed_by_content_not_path(upload_files):
    original = upload_files(_tone(0.5))
    copy = upload_files(_tone(0.5))
    results.put("wav2vec2", prediction_key("wav2vec2", original), {"prediction": "cached-for-this-audio"}, original)

    # Same audio under a different name reuses the cached result
    assert await run_inference(None, "wav2vec2", str(copy)) == "cached-for-this-audio"

    # Different audio written to the same path does not
    sf.write(copy, _tone(0.5, freq=440.0), 16000)
    assert await run_inference(None, "wav2vec2", str(copy)) != "cached-for-this-audio"
