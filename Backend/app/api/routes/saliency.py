from fastapi import APIRouter, HTTPException, Request
import asyncio
import logging
from typing import Optional
from pydantic import BaseModel
from app.services.saliency_service import generate_saliency, methods_for
from app.services.whisper_analysis import NoSpeechError
from app.services.dataset_service import resolve_file
from app.core.redis import get_result, cache_result
from app.core.security import UPLOAD_DIR, resolve_upload_path
from app.core.cache_keys import file_fingerprint

router = APIRouter()
logger = logging.getLogger(__name__)

ALLOWED_MODELS = ("whisper-base", "whisper-large", "wav2vec2")
SALIENCY_SCHEMA_VERSION = "v3"  # bump to bust stale caches after logic changes

class SaliencyRequest(BaseModel):
    model: str
    method: Optional[str] = None      # default: the first one the model offers
    word_index: Optional[int] = None  # Whisper: explain one word instead of the whole transcript
    file_path: Optional[str] = None
    dataset: Optional[str] = None
    dataset_file: Optional[str] = None
    no_cache: Optional[bool] = False

class SaliencyResponse(BaseModel):
    model: str
    method: str
    segments: list
    total_duration: float
    analysed_duration: float          # less than total_duration if the clip was too long
    target: str                       # what the scores explain, in words
    emotion: Optional[str] = None
    words: Optional[list] = None      # Whisper's transcript, to choose word_index from
    word_index: Optional[int] = None
    series: Optional[list] = None

def get_session_id(request: Request) -> Optional[str]:
    """Extract session ID from request (optional for backwards compatibility)"""
    return getattr(request.state, 'sid', None)

@router.post("/saliency/generate", response_model=SaliencyResponse)
async def generate_saliency_endpoint(http_request: Request, request: SaliencyRequest):
    if request.model not in ALLOWED_MODELS:
        raise HTTPException(status_code=400, detail=f"Unsupported model. Use one of: {', '.join(ALLOWED_MODELS)}")
    
    methods = methods_for(request.model)
    method = request.method or methods[0]
    if method not in methods:
        raise HTTPException(status_code=400, detail=f"{request.model} has no method {method}. Use one of: {', '.join(methods)}")
    if request.word_index is not None and request.model == "wav2vec2":
        raise HTTPException(status_code=400, detail="word_index only applies to Whisper models")
    
    session_id = get_session_id(http_request)
    
    resolved_path = None
    if request.file_path:
        try:
            resolved_path = resolve_upload_path(request.file_path)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Audio file not found")
    elif request.dataset and request.dataset_file:
        try:
            resolved_path = resolve_file(request.dataset, request.dataset_file, session_id)
        except (FileNotFoundError, ValueError) as e:
            raise HTTPException(status_code=404, detail=str(e))
    else:
        raise HTTPException(
            status_code=400,
            detail="Missing audio reference. Provide either 'file_path' or 'dataset' + 'dataset_file'."
        )
    
    if not resolved_path.exists():
        raise HTTPException(status_code=404, detail="Audio file not found")
    
    # Same content fingerprint the inference routes use, so cached predictions are reused
    file_content_hash = file_fingerprint(resolved_path)
    cache_key = f"saliency_{SALIENCY_SCHEMA_VERSION}_{request.model}_{method}_{file_content_hash}"
    if request.word_index is not None:
        cache_key += f"_w{request.word_index}"
    
    if not request.no_cache:
        cached_result = await get_result("saliency", cache_key)
        if cached_result is not None:
            logger.info(f"Returning cached saliency for {resolved_path}")
            return SaliencyResponse(**cached_result)
    
    try:
        result = await asyncio.to_thread(
            generate_saliency, str(resolved_path), request.model, method, request.word_index
        )
        
        await cache_result("saliency", cache_key, result, ttl=6*60*60)
        logger.info(f"Cached saliency for {resolved_path}")
        
        return SaliencyResponse(**result)
        
    except NoSpeechError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("Error generating saliency")
        raise HTTPException(status_code=500, detail=f"Saliency generation failed: {str(e)}")

@router.get("/saliency/{method}/{model}/{file_id}")
async def get_saliency(method: str, model: str, file_id: str):
    """Return a previously generated saliency result for an uploaded file, if cached."""
    try:
        resolved_path = resolve_upload_path(str(UPLOAD_DIR / file_id))
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Audio file not found")
    # Must match the key built by /saliency/generate
    cache_key = f"saliency_{SALIENCY_SCHEMA_VERSION}_{model}_{method}_{file_fingerprint(resolved_path)}"
    
    cached_result = await get_result("saliency", cache_key)
    if cached_result is None:
        raise HTTPException(status_code=404, detail="Saliency not found")
    
    return SaliencyResponse(**cached_result)
