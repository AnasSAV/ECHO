from __future__ import annotations
import logging
from urllib.parse import unquote

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from app.core.file_responses import ranged_file_response
from typing import List
import os
from app.services.dataset_service import (
    load_metadata,
    resolve_file,
    media_type_for,
)
router = APIRouter()
logger = logging.getLogger(__name__)


def get_session_id(request: Request) -> str:
    """Extract session ID from request (optional for backwards compatibility)"""
    return getattr(request.state, 'sid', None)


@router.get("/{dataset}/metadata")
async def get_dataset_metadata(dataset: str, request: Request) -> JSONResponse:
    try:
        # URL decode the dataset parameter to handle colons in custom dataset names
        dataset = unquote(dataset)
        session_id = get_session_id(request)
        rows: List[dict] = load_metadata(dataset, session_id)
        return JSONResponse(content=rows)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read CSV: {e}")


@router.get("/{dataset}/file/{file_path:path}")
@router.head("/{dataset}/file/{file_path:path}")
async def serve_dataset_file(dataset: str, file_path: str, request: Request):
    logger.info(f"serve_dataset_file called: dataset='{dataset}', file_path='{file_path}'")
    try:
        # URL decode the dataset parameter to handle colons in custom dataset names
        dataset = unquote(dataset)
        logger.info(f"After URL decode: dataset='{dataset}'")
        session_id = get_session_id(request)
        audio_path = resolve_file(dataset, file_path, session_id)
        logger.info(f"Resolved audio path: {audio_path}")
    except ValueError as e:
        # Unknown dataset
        logger.error(f"ValueError in serve_dataset_file: {e}")
        raise HTTPException(status_code=404, detail=str(e))
    except FileNotFoundError as e:
        logger.error(f"FileNotFoundError in serve_dataset_file: {e}")
        raise HTTPException(status_code=404, detail=str(e))

    try:
        media_type = media_type_for(audio_path)
    except ValueError as e:
        # Unsupported media type
        raise HTTPException(status_code=415, detail=str(e))

    return ranged_file_response(request, audio_path, media_type, headers={
        "Cache-Control": "private, max-age=3600",
        "Content-Disposition": f"inline; filename=\"{audio_path.name}\"",
        "X-Content-Type-Options": "nosniff",
    })
