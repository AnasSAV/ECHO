"""Attention: Whisper's raw weights and word-to-word pairs, and the emotion model's over time."""
from pathlib import Path

from fastapi import APIRouter, Request

from app.api.common import audio_path_or_404, failures_as_http, model_or_400
from app.api.schemas import AudioRequest, EmotionAttention, HeadRequest, TranscriptWords, WhisperAttention
from app.core.cache_keys import file_fingerprint
from app.core.work import model_lane
from app.services import results
from app.services.emotion_attention import emotion_attention
from app.services.model_registry import EMOTION, TRANSCRIPTION
from app.services.whisper_analysis import attention_pairs, recent_analysis, transcribe_with_attention, word_chunks

router = APIRouter()

ATTENTION_VERSION = "v4"  # raise it when the results change


def _model_and_audio(http_request: Request, request: AudioRequest, task: str) -> tuple[str, Path]:
    model = model_or_400(http_request, request.model, task).id
    return model, audio_path_or_404(http_request, request.file_path, request.dataset, request.dataset_file)


async def _stored(model: str, name: str, path: Path, compute, *args) -> dict:
    with failures_as_http("Attention extraction failed"):
        return await results.get_or_compute(
            model_lane(model), model, f"{model}_{name}_{file_fingerprint(path)}", path, compute, *args)


@router.post("/inferences/whisper-attention")
async def get_whisper_with_attention(http_request: Request, request: AudioRequest):
    """Whisper transcript, word times, and decoder self-attention of every layer and head"""
    model, path = _model_and_audio(http_request, request, TRANSCRIPTION)
    return await _stored(model, f"attention_{ATTENTION_VERSION}", path, transcribe_with_attention, str(path), model)


@router.post("/inferences/attention-pairs", response_model=WhisperAttention)
async def extract_attention_pairs(http_request: Request, request: HeadRequest):
    """Attention of one decoder head: between words, and over the audio"""
    model, path = _model_and_audio(http_request, request, TRANSCRIPTION)
    return await _stored(model, f"attention_pairs_{ATTENTION_VERSION}_l{request.layer}_h{request.head}", path,
                         lambda: attention_pairs(str(path), model, request.layer, request.head))


def _words(path: str, model: str) -> dict:
    analysis = recent_analysis(path, model)
    return {"text": analysis.text, "words": word_chunks(analysis),
            "total_duration": analysis.duration, "analysed_duration": analysis.analysed_duration}


@router.post("/inferences/whisper-words", response_model=TranscriptWords)
async def whisper_words(http_request: Request, request: AudioRequest):
    """The words of Whisper's transcript, and when each was spoken"""
    model, path = _model_and_audio(http_request, request, TRANSCRIPTION)
    return await _stored(model, f"words_{ATTENTION_VERSION}", path, _words, str(path), model)


@router.post("/inferences/emotion-attention", response_model=EmotionAttention)
async def get_emotion_attention(http_request: Request, request: HeadRequest):
    """Attention of one head of an emotion model between the moments of a clip"""
    model, path = _model_and_audio(http_request, request, EMOTION)
    return await _stored(model, f"emotion_attention_v1_l{request.layer}_h{request.head}", path,
                         emotion_attention, str(path), model, request.layer, request.head)
