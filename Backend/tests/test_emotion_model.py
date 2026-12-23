"""The application's own emotion model: WavLM with the classifier of scripts/train_emotion_model.py."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from app.core.settings import settings
from app.services import dataset_service, explanation_check, model_registry, saliency_service, wavlm_emotion
from app.services import model_loader_service as mls
from app.services.dataset_catalog import DATASETS
from app.services.emotion_attention import emotion_attention

spec = importlib.util.spec_from_file_location("train_emotion_model", Path(__file__).resolve().parents[1] / "scripts" / "train_emotion_model.py")
training = importlib.util.module_from_spec(spec)
spec.loader.exec_module(training)


def test_the_app_says_what_it_was_trained_on():
    said = set(model_registry.get_model("wavlm").trained_on)
    samples = {s.id for s in DATASETS.values() if s.sample_of in training.TRAIN}
    assert said == {*training.TRAIN, *samples}
    assert not said & set(training.TEST)
    # Nothing that is limited to non-commercial use
    assert not any("NC" in DATASETS[name].license for name in training.TRAIN)


def test_temperature_can_be_set_for_all_models_or_left_to_each(monkeypatch):
    own = model_registry.get_model("wavlm").temperature
    assert mls.temperature_of("wavlm") == own and mls.temperature_of("wav2vec2") == 4.75
    monkeypatch.setattr(settings, "EMOTION_TEMPERATURE", 1.0)
    assert mls.temperature_of("wavlm") == mls.temperature_of("wav2vec2") == 1


def test_training_finds_the_layer_and_direction_that_matter():
    """And the weights it saves, without the scaling, give the same scores."""
    torch.manual_seed(1)
    y = torch.randint(7, (4000,), device=training.DEVICE)
    x = torch.randn(4000, 3, 32, device=training.DEVICE) * 5 + 3
    x[torch.arange(4000), 1, y] += 25
    model = training.train(x, y)
    assert model.layer_weights.argmax() == 1
    logits = training.scores(model, x)
    assert (logits.argmax(1) == y).float().mean() > 0.95
    w = model.weights()
    pooled = (x * w["layer_weights"].softmax(0)[None, :, None]).sum(1)
    again = (pooled @ w["projector.weight"].T + w["projector.bias"]) @ w["classifier.weight"].T + w["classifier.bias"]
    assert torch.allclose(again, logits, atol=1e-2)


def test_temperature_undoes_overconfidence():
    torch.manual_seed(0)
    logits = torch.randn(20000, 7)
    y = torch.distributions.Categorical(logits=logits).sample()
    assert training.fit_temperature([logits * 3], [y]) == pytest.approx(3, abs=0.2)


@pytest.mark.models
def test_the_trained_classifier_is_what_runs():
    model = mls.get_emotion("wavlm").model
    for name, value in load_file(wavlm_emotion.WEIGHTS).items():
        assert torch.equal(model.get_parameter(name).detach().cpu(), value), name
    assert wavlm_emotion.WEIGHTS.stat().st_size < 2_000_000


@pytest.mark.models
def test_new_recordings_are_mostly_recognised():
    """RAVDESS was not trained on. Chance is 14%."""
    if not dataset_service.DATASET_PATHS["ravdess"].exists():
        pytest.skip("RAVDESS subset not present")
    paths, y = training.clips_of("ravdess")
    found = np.array([training.LABELS.index(mls.predict_emotion_wave2vec(p, model="wavlm")["predicted_emotion"]) for p in paths])
    assert training.balanced_accuracy(found, y) > 0.5


@pytest.mark.models
def test_every_view_works_for_it(speechlike_wav):
    clip = str(speechlike_wav)
    prediction = mls.predict_emotion_wave2vec(clip, return_attention=True, model="wavlm")
    assert set(prediction["probabilities"]) == set(wavlm_emotion.LABELS)
    assert sum(prediction["probabilities"].values()) == pytest.approx(1)
    assert np.array(prediction["attention"]).shape[:2] == (24, 16)

    attention = emotion_attention(clip, "wavlm", 23, 15)
    np.testing.assert_allclose(np.array(attention["matrix"]).sum(axis=1), 1, atol=1e-2)
    for method in saliency_service.EMOTION_METHODS:
        saliency = saliency_service.generate_saliency(clip, "wavlm", method)
        assert saliency["emotion"] == prediction["predicted_emotion"]
        assert max(s["intensity"] for s in saliency["segments"]) == 1
    assert explanation_check.check_explanation(clip, "wavlm")["before"] == prediction["predicted_emotion"]


@pytest.mark.models
def test_embedding_is_what_the_classifier_sees(speechlike_wav):
    emo = mls.get_emotion("wavlm")
    embedding = torch.tensor(mls.extract_wav2vec2_embeddings(str(speechlike_wav), "wavlm"), device=emo.device)
    with torch.no_grad():
        probabilities = (emo.model.classifier(emo.model.projector(embedding)) / mls.temperature_of("wavlm")).softmax(-1)
    expected = mls.predict_emotion_wave2vec(str(speechlike_wav), model="wavlm")["probabilities"]
    np.testing.assert_allclose(probabilities.cpu(), list(expected.values()), atol=1e-3)
