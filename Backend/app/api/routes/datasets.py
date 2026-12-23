from __future__ import annotations
import asyncio
import logging
from urllib.parse import unquote

from fastapi import APIRouter, HTTPException, Request
from app.core.file_responses import ranged_file_response
from typing import Dict, List, Optional
from app.api.schemas import DatasetSummary
from app.services.dataset_service import (
    installed_datasets,
    load_metadata,
    resolve_file,
    media_type_for,
)
from app.services.model_registry import all_models

router = APIRouter()
logger = logging.getLogger(__name__)


def get_session_id(request: Request) -> str:
    """Extract session ID from request (optional for backwards compatibility)"""
    return getattr(request.state, 'sid', None)


@router.get("/datasets", response_model=List[DatasetSummary])
async def list_datasets():
    """The built-in datasets that have been downloaded"""
    return [{**dataset, "trained_on": [m.id for m in all_models().values() if dataset["id"] in m.trained_on]}
            for dataset in await asyncio.to_thread(installed_datasets)]


@router.get("/{dataset}/metadata", response_model=List[Dict[str, Optional[str]]])
async def get_dataset_metadata(dataset: str, request: Request):
    try:
        # URL decode the dataset parameter to handle colons in custom dataset names
        dataset = unquote(dataset)
        session_id = get_session_id(request)
        rows = await asyncio.to_thread(load_metadata, dataset, session_id)
        return rows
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
