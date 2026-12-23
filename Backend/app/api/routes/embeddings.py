"""Embeddings: per file, and reduced to 2D/3D for a set of files."""
import asyncio
import logging
from pathlib import Path

import numpy as np
from fastapi import APIRouter, Body, HTTPException, Request

from app.api.common import get_session_id, upload_path_or_404
from app.core.cache_keys import file_fingerprint
from app.core.redis import cache_result, get_result
from app.services.dataset_service import resolve_file
from app.services.model_loader_service import (
    extract_wav2vec2_embeddings,
    extract_whisper_embeddings,
    reduce_dimensions,
)

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/inferences/embeddings")
async def extract_embeddings_endpoint(
    http_request: Request,
    request: dict = Body(..., examples=[{
        "model": "whisper-base",
        "dataset": "common-voice",
        "files": ["sample-001.mp3", "sample-002.mp3"],
        "reduction_method": "pca",
        "n_components": 3
    }])
):
    """Extract embeddings from multiple audio files and optionally reduce dimensions"""
    model = request.get("model")
    dataset = request.get("dataset")
    files = request.get("files", [])
    reduction_method = request.get("reduction_method", "pca")
    n_components = request.get("n_components", 3)
    
    if not model or not dataset or not files:
        raise HTTPException(status_code=400, detail="Model, dataset, and files are required")
    
    session_id = get_session_id(http_request)
    logger.info(f"Extracting embeddings for {len(files)} files with model {model}")
    
    embeddings_data = []
    embeddings_list = []
    
    for filename in files:
        try:
            # Resolve the file path
            resolved_path = resolve_file(dataset, filename, session_id)
            
            # Create cache key for embeddings
            file_content_hash = file_fingerprint(resolved_path)
            cache_key = f"{model}_embeddings_{file_content_hash}"
            
            # Check if embeddings are cached
            cached_embeddings = await get_result(model, cache_key)
            
            if cached_embeddings is not None:
                embedding = cached_embeddings.get("embedding")
                logger.info(f"Using cached embeddings for {filename}")
            else:
                # Extract embeddings based on model type
                if model.startswith("whisper"):
                    model_size = "base" if "base" in model else "large"
                    embedding = await asyncio.to_thread(extract_whisper_embeddings, str(resolved_path), model_size)
                elif model == "wav2vec2":
                    embedding = await asyncio.to_thread(extract_wav2vec2_embeddings, str(resolved_path))
                else:
                    raise HTTPException(status_code=400, detail=f"Embedding extraction not supported for model: {model}")
                
                # Cache the embeddings (24 hours TTL since embeddings don't change)
                await cache_result(model, cache_key, {"embedding": embedding.tolist()}, ttl=24*60*60)
                logger.info(f"Cached embeddings for {filename}")
            
            # Convert back to numpy array if it was cached as list
            if isinstance(embedding, list):
                embedding = np.array(embedding)
            
            embeddings_data.append({
                "filename": filename,
                "embedding": embedding.tolist(),
                "embedding_dim": len(embedding)
            })
            embeddings_list.append(embedding)
            
        except (FileNotFoundError, ValueError) as e:
            logger.warning(f"Skipping {filename}: {str(e)}")
            continue
        except Exception as e:
            logger.error(f"Error extracting embeddings for {filename}: {str(e)}")
            continue
    
    if not embeddings_list:
        raise HTTPException(status_code=400, detail="No valid embeddings could be extracted")
    
    logger.info(f"Successfully extracted embeddings for {len(embeddings_list)} files")
    
    # Perform dimensionality reduction if requested
    reduced_embeddings = None
    if reduction_method and len(embeddings_list) > 1:
        try:
            reduced_embeddings = await asyncio.to_thread(
                reduce_dimensions, embeddings_list, reduction_method, n_components
            )
            logger.info(f"Reduced {len(embeddings_list)} embeddings from {embeddings_list[0].shape[0]}D to {n_components}D using {reduction_method}")
        except Exception as e:
            logger.warning(f"Dimensionality reduction failed: {str(e)}")
            # Return error details for debugging
            response_error = {
                "error": f"Dimensionality reduction failed: {str(e)}",
                "embeddings_count": len(embeddings_list),
                "embedding_dimension": embeddings_list[0].shape[0] if embeddings_list else 0
            }
            raise HTTPException(status_code=500, detail=response_error)
    
    # Prepare response
    response = {
        "model": model,
        "dataset": dataset,
        "reduction_method": reduction_method,
        "n_components": n_components,
        "embeddings": embeddings_data,
        "total_files": len(embeddings_data),
        "original_dimension": embeddings_list[0].shape[0] if embeddings_list else 0
    }
    
    if reduced_embeddings is not None:
        response["reduced_embeddings"] = [
            {
                "filename": embeddings_data[i]["filename"],
                "coordinates": reduced_embeddings[i].tolist()
            }
            for i in range(len(reduced_embeddings))
        ]
    
    return response


async def get_or_compute_embedding(model: str, resolved_path: Path) -> np.ndarray:
    """Pooled embedding of one audio file for `model`, cached by file content for 24 h."""
    file_content_hash = file_fingerprint(resolved_path)
    cache_key = f"{model}_embeddings_{file_content_hash}"
    
    cached_embeddings = await get_result(model, cache_key)
    if cached_embeddings is not None:
        logger.info(f"Using cached embeddings for {resolved_path}")
        return np.array(cached_embeddings.get("embedding"))
    
    if model.startswith("whisper"):
        model_size = "base" if "base" in model else "large"
        embedding = await asyncio.to_thread(extract_whisper_embeddings, str(resolved_path), model_size)
    elif model == "wav2vec2":
        embedding = await asyncio.to_thread(extract_wav2vec2_embeddings, str(resolved_path))
    else:
        raise ValueError(f"Embedding extraction not supported for model: {model}")
    
    await cache_result(model, cache_key, {"embedding": embedding.tolist()}, ttl=24*60*60)
    logger.info(f"Cached embeddings for {resolved_path}")
    return embedding


@router.post("/inferences/embeddings/single")
async def extract_single_embedding_endpoint(
    http_request: Request,
    request: dict = Body(..., examples=[{
        "model": "whisper-base",
        "file_path": "/path/to/audio.wav",
        "dataset": "common-voice",
        "dataset_file": "sample-001.mp3"
    }])
):
    """Extract embeddings from a single audio file"""
    model = request.get("model")
    file_path = request.get("file_path")
    dataset = request.get("dataset")
    dataset_file = request.get("dataset_file")
    
    if not model:
        raise HTTPException(status_code=400, detail="Model is required")
    
    session_id = get_session_id(http_request)
    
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
    
    if not (model.startswith("whisper") or model == "wav2vec2"):
        raise HTTPException(status_code=400, detail=f"Embedding extraction not supported for model: {model}")
    embedding = await get_or_compute_embedding(model, resolved_path)
    
    return {
        "model": model,
        "file_path": str(resolved_path),
        "embedding": embedding.tolist(),
        "embedding_dim": len(embedding)
    }
