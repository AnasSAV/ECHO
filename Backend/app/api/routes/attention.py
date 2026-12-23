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
from app.services.model_loader_service import (
    process_attention_into_pairs,
    transcribe_whisper_with_attention,
    transcribe_whisper_with_timestamps,
)

logger = logging.getLogger(__name__)
router = APIRouter()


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
    """Get Whisper transcription with attention weights"""
    model = request.get("model", "whisper-base")
    file_path = request.get("file_path")
    dataset = request.get("dataset")
    dataset_file = request.get("dataset_file")
    
    session_id = get_session_id(http_request)
    
    # Validate model
    if not model.startswith("whisper"):
        raise HTTPException(status_code=400, detail="This endpoint is only for Whisper models")
    
    # Resolve file path
    resolved_path = None
    if file_path:
        resolved_path = upload_path_or_404(file_path)
    elif dataset and dataset_file:
        try:
            resolved_path = resolve_file(dataset, dataset_file, session_id)
        except (FileNotFoundError, ValueError) as e:
            raise HTTPException(status_code=404, detail=str(e))
    else:
        raise HTTPException(
            status_code=400,
            detail="Missing audio reference. Provide either 'file_path' or 'dataset' + 'dataset_file'."
        )
    
    if not resolved_path.exists():
        raise HTTPException(status_code=404, detail="Audio file not found")
    
    # Create cache key for attention predictions (v2 to avoid old cache)
    file_content_hash = file_fingerprint(resolved_path)
    cache_key = f"{model}_attention_v2_{file_content_hash}"
    
    # Check if result is cached
    cached_result = await get_result(model, cache_key)
    if cached_result is not None:
        logger.info(f"Returning cached {model} attention result for {resolved_path}")
        cached_prediction = cached_result.get("prediction", cached_result)
        # Debug: Check if cached result has attention
        cached_has_attention = cached_prediction.get("attention") is not None if isinstance(cached_prediction, dict) else False
        cached_layers = len(cached_prediction.get("attention", [])) if cached_has_attention else 0
        logger.info(f"Cached result has attention: {cached_has_attention}, layers: {cached_layers}")
        return cached_prediction
    
    # Get transcription with attention
    try:
        model_size = "base" if "base" in model else "large"
        result = await asyncio.to_thread(transcribe_whisper_with_attention, str(resolved_path), model_size)
        
        # Cache the result
        await cache_result(model, cache_key, {"prediction": result}, ttl=6*60*60)
        logger.info(f"Cached {model} attention prediction for {resolved_path}")
        
        # Debug: Log if attention data is present
        has_attention = result.get("attention") is not None
        logger.info(f"Whisper result has attention data: {has_attention}")
        if has_attention:
            attention_shape = f"layers: {len(result['attention'])}"
            logger.info(f"Attention shape: {attention_shape}")
        
        return result
        
    except Exception as e:
        logger.error(f"Error getting {model} transcription with attention: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Transcription with attention failed: {str(e)}")


@router.post("/inferences/attention-pairs")
async def extract_attention_pairs_endpoint(
    http_request: Request,
    request: dict = Body(..., examples=[{
        "model": "whisper-base",
        "file_path": "/path/to/audio.wav", 
        "dataset": "common-voice",
        "dataset_file": "sample-001.mp3",
        "layer": 6,
        "head": 0
    }])
):
    """Extract word-to-word attention relationships and timestamp-level attention from Whisper model"""
    try:
        
        # Get session ID following the exact pattern as other endpoints
        session_id = get_session_id(http_request)
        
        # Extract parameters
        model = request.get("model", "whisper-base")
        file_path = request.get("file_path")
        dataset = request.get("dataset")
        dataset_file = request.get("dataset_file")
        layer_idx = request.get("layer", 6)
        head_idx = request.get("head", 0)

        # Validate model (following your pattern)
        if "whisper" not in model.lower():
            raise HTTPException(status_code=400, detail="Attention pairs extraction only supports Whisper models")
        
        # Resolve file path following your exact pattern
        resolved_path: Optional[Path] = None
        
        if file_path:
            resolved_path = upload_path_or_404(file_path)
        elif dataset and dataset_file:
            try:
                resolved_path = resolve_file(dataset, dataset_file, session_id)
            except FileNotFoundError as e:
                raise HTTPException(status_code=404, detail=str(e))
            except ValueError as e:
                raise HTTPException(status_code=404, detail=str(e))
            except Exception as e:
                raise HTTPException(status_code=404, detail=f"File resolution error: {str(e)}")
        else:
            raise HTTPException(
                status_code=400,
                detail="Missing audio reference. Provide either 'file_path' or 'dataset' + 'dataset_file'."
            )
        
        logger.info(f"Final resolved_path before existence check: {resolved_path}")
        logger.info(f"Path exists? {resolved_path.exists() if resolved_path else 'None'}")
        
        if not resolved_path.exists():
            logger.error(f"Attention pairs: Audio file not found at {resolved_path}")
            raise HTTPException(status_code=404, detail="Audio file not found")
        
        # Additional validation for uploaded files
        if file_path and str(resolved_path).startswith("uploads/"):
            logger.info(f"Processing uploaded file for attention pairs: {resolved_path}")
        elif dataset:
            logger.info(f"Processing dataset file for attention pairs: dataset={dataset}, file={dataset_file}")
        
        # Create cache key following your pattern
        file_content_hash = file_fingerprint(resolved_path)
        cache_key = f"{model}_attention_pairs_{file_content_hash}_l{layer_idx}_h{head_idx}"
        
        # Check cache following your pattern
        cached_result = await get_result(model, cache_key)
        if cached_result is not None:
            logger.info(f"Returning cached attention pairs for {resolved_path}")
            return cached_result
        
        # Extract attention pairs using your existing infrastructure
        model_size = "base" if "base" in model else "large"
        
        # Use your existing attention function as base
        attention_result = await asyncio.to_thread(transcribe_whisper_with_attention, str(resolved_path), model_size)
        
        # Check if attention extraction failed (returns None for research integrity)
        if attention_result is None:
            logger.warning(f"Attention extraction failed for {resolved_path} - returning error instead of mock data")
            raise HTTPException(
                status_code=422, 
                detail="Attention extraction failed. This model/file combination does not support attention analysis."
            )
        
        logger.info(f"Attention result type: {type(attention_result)}")
        logger.info(f"Attention result keys: {list(attention_result.keys()) if isinstance(attention_result, dict) else 'Not a dict'}")
        
        if not attention_result or "attention" not in attention_result:
            logger.error(f"No attention in result. Available keys: {list(attention_result.keys()) if attention_result else 'None'}")
            raise HTTPException(status_code=422, detail="Attention data not available for this model/file combination")
        
        # Also get timestamps separately since attention result doesn't include them
        timestamp_result = await asyncio.to_thread(transcribe_whisper_with_timestamps, str(resolved_path), model_size)
        
        # Combine attention and timestamp data
        combined_result = {
            **attention_result,
            "chunks": timestamp_result.get("chunks", []),
            "audio": timestamp_result.get("audio"),
            "sample_rate": timestamp_result.get("sample_rate")
        }
        
        # Process attention data into pairs and timeline format
        
        attention_pairs_data = process_attention_into_pairs(
            combined_result,
            str(resolved_path),
            model_size,
            layer_idx,
            head_idx
        )
        
        # Check if processing also failed
        if attention_pairs_data is None:
            logger.warning(f"Attention processing failed for {resolved_path}")
            raise HTTPException(
                status_code=422, 
                detail="Attention data processing failed. Unable to generate attention pairs for this audio."
            )
        
        # Cache result following your pattern
        await cache_result(model, cache_key, attention_pairs_data, ttl=24*60*60)
        
        logger.info(f"Generated attention pairs: {len(attention_pairs_data.get('attention_pairs', []))} pairs")
        
        return attention_pairs_data
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"=== UNEXPECTED EXCEPTION: {e} ===")
        import traceback
        logger.error(f"Full traceback: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"Attention extraction failed: {str(e)}")
