"""Saliency: which parts of a clip an output is based on, and whether that explanation holds."""
from fastapi import APIRouter, HTTPException, Request

from app.api.common import audio_path_or_404, failures_as_http, model_or_400
from app.api.schemas import ExplanationCheck, Saliency, SaliencyRequest
from app.core.cache_keys import file_fingerprint
from app.core.security import UPLOAD_DIR, resolve_upload_path
from app.core.work import model_lane
from app.services import results
from app.services.explanation_check import check_explanation
from app.services.model_registry import EMOTION
from app.services.saliency_service import generate_saliency, methods_for

router = APIRouter()

SALIENCY_SCHEMA_VERSION = "v3"  # raise it when the results change


def _method_or_400(http_request: Request, request: SaliencyRequest) -> str:
    """The method to use, once the model is known to have it."""
    spec = model_or_400(http_request, request.model)
    methods = methods_for(request.model)
    method = request.method or methods[0]
    if method not in methods:
        raise HTTPException(status_code=400, detail=f"{request.model} has no method {method}. Use one of: {', '.join(methods)}")
    if request.word_index is not None and spec.task == EMOTION:
        raise HTTPException(status_code=400, detail="word_index only applies to Whisper models")
    return method


@router.post("/saliency/generate", response_model=Saliency)
async def generate_saliency_endpoint(http_request: Request, request: SaliencyRequest):
    method = _method_or_400(http_request, request)
    path = audio_path_or_404(http_request, request.file_path, request.dataset, request.dataset_file)
    key = f"saliency_{SALIENCY_SCHEMA_VERSION}_{request.model}_{method}_{file_fingerprint(path)}"
    if request.word_index is not None:
        key += f"_w{request.word_index}"
    with failures_as_http("Saliency generation failed"):
        return await results.get_or_compute(
            model_lane(request.model), "saliency", key, path,
            generate_saliency, str(path), request.model, method, request.word_index, fresh=request.no_cache)


@router.post("/saliency/check", response_model=ExplanationCheck)
async def check_explanation_endpoint(http_request: Request, request: SaliencyRequest):
    """Test an explanation: silence what it calls important, and compare with silencing at random"""
    method = _method_or_400(http_request, request)
    path = audio_path_or_404(http_request, request.file_path, request.dataset, request.dataset_file)
    key = f"check_v1_{request.model}_{method}_{request.word_index}_{file_fingerprint(path)}"
    with failures_as_http("The check failed"):
        return await results.get_or_compute(
            model_lane(request.model), "saliency", key, path,
            check_explanation, str(path), request.model, method, request.word_index)


@router.get("/saliency/{method}/{model}/{file_id}", response_model=Saliency)
async def get_saliency(http_request: Request, method: str, model: str, file_id: str):
    """The saliency of an uploaded file, if it was generated before."""
    model_or_400(http_request, model)
    try:
        path = resolve_upload_path(str(UPLOAD_DIR / file_id))
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Audio file not found")
    # Must match the key built by /saliency/generate
    stored = results.get("saliency", f"saliency_{SALIENCY_SCHEMA_VERSION}_{model}_{method}_{file_fingerprint(path)}")
    if stored is None:
        raise HTTPException(status_code=404, detail="Saliency not found")
    return stored
