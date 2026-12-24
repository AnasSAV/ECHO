"""What the models and the audio analysis say about one file, computed once and then stored."""
from functools import partial
from pathlib import Path
from typing import Callable

import numpy as np

from app.core.cache_keys import file_fingerprint
from app.core.work import audio_lane, model_lane
from app.services import results
from app.services.languages import language_of
from app.services.layer_probe import layers_of_clip
from app.services.model_loader_service import (
    extract_audio_frequency_features,
    extract_wav2vec2_embeddings,
    extract_whisper_embeddings,
    predict_emotion_wave2vec,
    temperature_of,
    transcribe_whisper,
)
from app.services.model_registry import TRANSCRIPTION, ModelSpec, all_models, get_model, is_transcription


def _function(spec: ModelSpec) -> Callable:
    return partial(transcribe_whisper, spec.id) if spec.task == TRANSCRIPTION \
        else partial(predict_emotion_wave2vec, model=spec.id)


# Each takes the path of a file and returns a transcript, or the emotion with its probabilities
MODEL_FUNCTIONS = {spec.id: _function(spec) for spec in all_models().values()}


def prediction_key(model: str, path: Path) -> str:
    """Key of a prediction: the audio, and the settings that the result depends on."""
    spec = get_model(model)
    setting = language_of(path) if spec.task == TRANSCRIPTION else f"t{temperature_of(model):g}"
    return f"{model}_v5_{setting}_{file_fingerprint(path)}"


def _predict(model: str, path: str) -> dict:
    result = (MODEL_FUNCTIONS.get(model) or _function(get_model(model)))(path)
    return {"prediction": result["predicted_emotion"], "details": result} if isinstance(result, dict) \
        else {"prediction": result}


async def prediction(model: str, path: Path) -> dict:
    """
    What a model makes of a file: {"prediction": text or emotion}, and for emotion models
    "details" with the probabilities.
    """
    return await results.get_or_compute(
        model_lane(model), model, prediction_key(model, path), path, _predict, model, str(path))


def _embed(model: str, path: str) -> dict:
    extract = extract_whisper_embeddings if is_transcription(model) else extract_wav2vec2_embeddings
    return {"embedding": np.asarray(extract(path, model)).tolist()}


async def embedding(model: str, path: Path) -> np.ndarray:
    """The model's pooled embedding of a file."""
    # v2: Whisper embeddings leave out the padding
    key = f"{model}_embeddings_v2_{file_fingerprint(path)}"
    stored = await results.get_or_compute(model_lane(model), model, key, path, _embed, model, str(path))
    return np.array(stored["embedding"])


async def layers(model: str, path: Path) -> dict:
    """What every layer of the model makes of a file, see layer_probe.py."""
    key = f"{model}_layers_v1_{file_fingerprint(path)}"
    return await results.get_or_compute(model_lane(model), model, key, path, layers_of_clip, str(path), model)


def known_layers(model: str, paths: list[Path]) -> list[dict | None]:
    """The same for many files, None for those that weren't computed yet."""
    return results.get_many(model, [f"{model}_layers_v1_{file_fingerprint(path)}" for path in paths])


async def audio_features(path: Path) -> dict:
    """Spectral, energy and tempo features by name. The same for every model."""
    key = f"audio_frequency_{file_fingerprint(path)}"
    return await results.get_or_compute(
        audio_lane, "audio_frequency", key, path, lambda: extract_audio_frequency_features(str(path)))
