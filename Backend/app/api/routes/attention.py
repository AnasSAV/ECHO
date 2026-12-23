"""Attention: Whisper's raw weights and word-to-word pairs, and the emotion model's over time."""
import asyncio
import logging
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Body, HTTPException, Request

from app.api.common import AudioRequest, audio_path_or_404, model_or_400
from app.core.cache_keys import file_fingerprint
from app.core.redis import cache_result, get_result
from app.services.model_registry import EMOTION, TRANSCRIPTION
from app.services.emotion_attention import emotion_attention
from app.services.whisper_analysis import NoSpeechError, attention_pairs, recent_analysis, transcribe_with_attention, word_chunks

logger = logging.getLogger(__name__)
router = APIRouter()

ATTENTION_CACHE_VERSION = "v4"  # bump when the results change


def _model_and_audio(http_request: Request, request: dict, task: str = TRANSCRIPTION) -> tuple[str, Path]:
    model = model_or_400(request.get("model"), task).id
    return model, audio_path_or_404(http_request, *(request.get(k) for k in ("file_path", "dataset", "dataset_file")))


def _layer_and_head(request: dict) -> tuple[Optional[int], int]:
    """Without a layer, the services take the middle one."""
    try:
        layer = request.get("layer")
        return (None if layer is None else int(layer)), int(request.get("head") or 0)
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="layer and head must be whole numbers")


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
    model, path = _model_and_audio(http_request, request)
    cache_key = f"{model}_attention_{ATTENTION_CACHE_VERSION}_{file_fingerprint(path)}"
    return await _cached(model, cache_key, 6 * 60 * 60, transcribe_with_attention, str(path), model)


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
    model, path = _model_and_audio(http_request, request)
    layer, head = _layer_and_head(request)
    cache_key = f"{model}_attention_pairs_{ATTENTION_CACHE_VERSION}_{file_fingerprint(path)}_l{layer}_h{head}"
    return await _cached(model, cache_key, 24 * 60 * 60, attention_pairs, str(path), model, layer, head)


def _words(path: str, model: str) -> dict:
    analysis = recent_analysis(path, model)
    return {"text": analysis.text, "words": word_chunks(analysis),
            "total_duration": analysis.duration, "analysed_duration": analysis.analysed_duration}


@router.post("/inferences/whisper-words")
async def whisper_words(http_request: Request, request: AudioRequest):
    """The words of Whisper's transcript, and when each was spoken"""
    model, path = _model_and_audio(http_request, request.model_dump())
    cache_key = f"{model}_words_{ATTENTION_CACHE_VERSION}_{file_fingerprint(path)}"
    return await _cached(model, cache_key, 6 * 60 * 60, _words, str(path), model)


@router.post("/inferences/emotion-attention")
async def get_emotion_attention(
    http_request: Request,
    request: dict = Body(..., examples=[{
        "model": "wav2vec2", "dataset": "ravdess", "dataset_file": "03-01-01-01-01-01-16.wav", "layer": 12, "head": 0
    }])
):
    """Attention of one head of an emotion model between the moments of a clip"""
    model, path = _model_and_audio(http_request, request, EMOTION)
    layer, head = _layer_and_head(request)
    cache_key = f"{model}_emotion_attention_v1_{file_fingerprint(path)}_l{layer}_h{head}"
    return await _cached(model, cache_key, 6 * 60 * 60, emotion_attention, str(path), model, layer, head)
