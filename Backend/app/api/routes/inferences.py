"""Run a model on one file, and check which files already have cached results."""
import asyncio
import logging
from functools import partial
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Body, HTTPException, Request

from app.api.common import get_session_id, model_or_400, upload_path_or_404
from app.core.cache_keys import file_fingerprint
from app.core.redis import cache_result, get_result, get_results
from app.core.settings import settings
from app.services.dataset_service import resolve_file
from app.services.model_loader_service import predict_emotion_wave2vec, temperature_of, transcribe_whisper
from app.services.model_registry import TRANSCRIPTION, all_models, get_model

logger = logging.getLogger(__name__)
router = APIRouter()

PREDICTION_TTL = 6 * 60 * 60

# Each takes the path of a file and returns a transcript, or the emotion with its probabilities
MODEL_FUNCTIONS = {
    spec.id: partial(transcribe_whisper, spec.id) if spec.task == TRANSCRIPTION
    else partial(predict_emotion_wave2vec, model=spec.id)
    for spec in all_models().values()
}


@router.get("/models")
async def list_models():
    """The models that can be chosen, and what each of them does"""
    return [{"id": m.id, "label": m.label, "task": m.task, "source": m.source, "built_in": m.built_in}
            for m in all_models().values()]


def prediction_key(model: str, path: Path) -> str:
    """Cache key of a prediction: the audio, and the settings that the result depends on."""
    spec = get_model(model)
    setting = settings.WHISPER_LANGUAGE if spec.task == TRANSCRIPTION else f"t{temperature_of(model):g}"
    return f"{model}_v5_{setting}_{file_fingerprint(path)}"


async def cached_prediction(model: str, path: Path) -> dict:
    """
    What a model makes of a file, from the cache if possible: {"prediction": text or emotion},
    and for emotion models "details" with the probabilities.
    """
    key = prediction_key(model, path)
    cached = await get_result(model, key)
    if cached is not None:
        return cached
    result = await asyncio.to_thread(MODEL_FUNCTIONS[model], str(path))
    payload = {"prediction": result["predicted_emotion"], "details": result} if isinstance(result, dict) \
        else {"prediction": result}
    await cache_result(model, key, payload, ttl=PREDICTION_TTL)
    return payload


@router.post("/inferences/run")
async def run_inference_endpoint(
    http_request: Request,
    request: dict = Body(..., examples=[{
        "model": "whisper-base",
        "file_path": "/path/to/audio.wav",
        "dataset": "common-voice", 
        "dataset_file": "sample-001.mp3"
    }])
):
    # Extract parameters from request body
    model = request.get("model")
    file_path = request.get("file_path")
    dataset = request.get("dataset")
    dataset_file = request.get("dataset_file")
    
    if not model:
        raise HTTPException(status_code=400, detail="Model is required")
    
    session_id = get_session_id(http_request)
    return await run_inference(model, file_path, dataset, dataset_file, session_id)


@router.post("/inferences/batch-check")
async def check_batch_cache(
    http_request: Request,
    request: dict = Body(..., examples=[{
        "model": "whisper-base",
        "dataset": "common-voice",
        "files": ["sample-001.mp3", "sample-002.mp3"]
    }])
):
    """Check which files in a batch already have cached predictions"""
    model = request.get("model")
    dataset = request.get("dataset") 
    files = request.get("files", [])
    
    if not model or not dataset:
        raise HTTPException(status_code=400, detail="Model and dataset are required")
    model_or_400(model)
    
    session_id = get_session_id(http_request)
    
    cached_results = {}
    missing_files = []
    found = []
    
    for filename in files:
        try:
            resolved_path = resolve_file(dataset, filename, session_id)
            found.append((filename, prediction_key(model, resolved_path)))
        except (FileNotFoundError, ValueError):
            # File doesn't exist or invalid dataset
            missing_files.append(filename)
    
    for (filename, _), cached_result in zip(found, await get_results(model, [key for _, key in found])):
        if cached_result is not None:
            cached_results[filename] = cached_result.get("prediction", cached_result)
        else:
            missing_files.append(filename)
    
    return {
        "cached_results": cached_results,
        "missing_files": missing_files,
        "cache_hit_rate": len(cached_results) / len(files) if files else 0
    }


async def run_inference(
    model: str,
    file_path: Optional[str] = None,
    dataset: Optional[str] = None,
    dataset_file: Optional[str] = None,
    session_id: Optional[str] = None,
):
    """Internal function for running inference - can be called directly or via HTTP endpoint"""
    logger.info(
        "inferences.run model=%s file_path=%s dataset=%s dataset_file=%s",
        model,
        file_path,
        dataset,
        dataset_file,
    )

    model_or_400(model)

    resolved_path: Optional[Path] = None

    if file_path:
        resolved_path = upload_path_or_404(file_path)
    elif dataset and dataset_file:
        try:
            # Resolve using service (enforces allowed datasets and basename-only)
            resolved_path = resolve_file(dataset, dataset_file, session_id)
        except FileNotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e))
        except ValueError as e:
            # Unknown dataset or other
            raise HTTPException(status_code=404, detail=str(e))
    else:
        raise HTTPException(
            status_code=400,
            detail="Missing audio reference. Provide either 'file_path' or 'dataset' + 'dataset_file'.",
        )

    if not resolved_path.exists():
        raise HTTPException(status_code=404, detail="Audio file not found")

    return (await cached_prediction(model, resolved_path))["prediction"]
