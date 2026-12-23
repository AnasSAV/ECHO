"""Whisper attention: raw weights and word-to-word pairs."""
import asyncio
import logging
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Body, HTTPException, Request

from app.api.common import get_session_id, upload_path_or_404
from app.core.cache_keys import file_fingerprint
from app.core.redis import cache_result, get_result
from app.services.dataset_service import resolve_file
from app.services.whisper_analysis import NoSpeechError, attention_pairs, transcribe_with_attention

logger = logging.getLogger(__name__)
router = APIRouter()

ATTENTION_CACHE_VERSION = "v3"  # bump when the results change


def _audio_and_size(http_request: Request, request: dict) -> tuple[str, Path, str]:
    """Model, audio path and Whisper size of a request body."""
    model = request.get("model", "whisper-base")
    if model not in ("whisper-base", "whisper-large"):
        raise HTTPException(status_code=400, detail="Attention is only available for whisper-base and whisper-large")
    file_path, dataset, dataset_file = (request.get(k) for k in ("file_path", "dataset", "dataset_file"))
    if file_path:
        path: Optional[Path] = upload_path_or_404(file_path)
    elif dataset and dataset_file:
        try:
            path = resolve_file(dataset, dataset_file, get_session_id(http_request))
        except (FileNotFoundError, ValueError) as e:
            raise HTTPException(status_code=404, detail=str(e))
    else:
        raise HTTPException(
            status_code=400,
            detail="Missing audio reference. Provide either 'file_path' or 'dataset' + 'dataset_file'."
        )
    if not path.exists():
        raise HTTPException(status_code=404, detail="Audio file not found")
    return model, path, model.split("-", 1)[1]


async def _cached(model: str, cache_key: str, ttl: int, compute, *args) -> dict:
    result = await get_result(model, cache_key)
    if result is not None:
        return result
    try:
        result = await asyncio.to_thread(compute, *args)
    except NoSpeechError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("Attention extraction failed")
        raise HTTPException(status_code=500, detail=f"Attention extraction failed: {e}")
    await cache_result(model, cache_key, result, ttl=ttl)
    return result


@router.post("/inferences/whisper-attention")
async def get_whisper_with_attention(
    http_request: Request,
    request: dict = Body(..., examples=[{
        "model": "whisper-base",
        "file_path": "/path/to/audio.wav",
        "dataset": "common-voice",
        "dataset_file": "sample-001.mp3"
    }])
):
    """Whisper transcript, word times, and decoder self-attention of every layer and head"""
    model, path, size = _audio_and_size(http_request, request)
    cache_key = f"{model}_attention_{ATTENTION_CACHE_VERSION}_{file_fingerprint(path)}"
    return await _cached(model, cache_key, 6 * 60 * 60, transcribe_with_attention, str(path), size)


@router.post("/inferences/attention-pairs")
async def extract_attention_pairs_endpoint(
    http_request: Request,
    request: dict = Body(..., examples=[{
        "model": "whisper-base",
        "file_path": "/path/to/audio.wav",
        "dataset": "common-voice",
        "dataset_file": "sample-001.mp3",
        "layer": 3,
        "head": 0
    }])
):
    """Attention of one decoder head: between words, and over the audio"""
    model, path, size = _audio_and_size(http_request, request)
    try:
        layer, head = int(request.get("layer", 3)), int(request.get("head", 0))
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="layer and head must be whole numbers")
    cache_key = f"{model}_attention_pairs_{ATTENTION_CACHE_VERSION}_{file_fingerprint(path)}_l{layer}_h{head}"
    return await _cached(model, cache_key, 24 * 60 * 60, attention_pairs, str(path), size, layer, head)
