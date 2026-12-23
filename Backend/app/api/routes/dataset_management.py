"""Custom datasets: audio files and labels that belong to a session."""
import asyncio
import logging
from pathlib import Path
from typing import List

from fastapi import APIRouter, File, Form, HTTPException, Request, Response, UploadFile

from app.api.schemas import (
    DatasetCreated,
    DatasetDeleted,
    DatasetFiles,
    DatasetInfo,
    DatasetList,
    DatasetUpload,
    LabelResult,
)
from app.core.file_responses import ranged_file_response
from app.core.security import read_upload_with_limit
from app.services.custom_dataset_service import (
    CustomDatasetManager,
    cleanup_session_datasets,
    format_custom_dataset_name,
    get_custom_dataset_manager,
)

router = APIRouter()
logger = logging.getLogger(__name__)

MEDIA_TYPES = {".wav": "audio/wav", ".mp3": "audio/mpeg", ".m4a": "audio/mp4", ".flac": "audio/flac"}


def get_session_id(request: Request) -> str:
    """Extract session ID from request"""
    session_id = getattr(request.state, "sid", None)
    if not session_id:
        raise HTTPException(status_code=400, detail="No session ID found")
    return session_id


def _manager(request: Request) -> CustomDatasetManager:
    return get_custom_dataset_manager(get_session_id(request))


def _dataset_or_404(manager: CustomDatasetManager, dataset_name: str) -> dict:
    try:
        info = manager.get_dataset_metadata(dataset_name)
    except ValueError:
        info = None  # not even a valid name
    if info is None:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_name}' not found")
    return info


@router.post("/dataset/create", response_model=DatasetCreated, status_code=201)
async def create_custom_dataset(
    request: Request,
    dataset_name: str = Form(..., description="Name for the custom dataset"),
):
    """Create a new custom dataset in the current session"""
    try:
        metadata = _manager(request).create_dataset(dataset_name)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {
        "message": "Dataset created successfully",
        # What other requests call it
        "dataset_name": format_custom_dataset_name(dataset_name),
        "original_name": dataset_name,
        "metadata": metadata,
    }


@router.post("/dataset/{dataset_name}/files", response_model=DatasetUpload)
async def upload_files_to_dataset(
    request: Request,
    response: Response,
    dataset_name: str,
    files: List[UploadFile] = File(..., description="Audio files to upload to the dataset"),
):
    """Upload multiple audio files to an existing custom dataset"""
    manager = _manager(request)
    for file in files:
        if not file.content_type or not file.content_type.startswith("audio/"):
            raise HTTPException(status_code=400, detail=f"Invalid file type for {file.filename}. Only audio files are allowed.")
        if Path(file.filename or "").suffix.lower() not in MEDIA_TYPES:
            raise HTTPException(status_code=400, detail=f"Invalid file extension for {file.filename}. Allowed: {', '.join(MEDIA_TYPES)}")

    uploaded_files, errors = [], []
    for file in files:
        data = await read_upload_with_limit(file)
        try:
            # In a thread: this writes the file and reads its header
            uploaded_files.append(await asyncio.to_thread(manager.add_file_to_dataset, dataset_name, file.filename, data))
        except Exception as e:
            logger.warning("Failed to add a file to a dataset: %s", e)
            errors.append(f"Failed to upload {file.filename}: {e}")

    message = f"Uploaded {len(uploaded_files)} files successfully"
    if errors:
        response.status_code = 207  # Multi-Status
        message += f" ({len(errors)} errors occurred)"
    try:
        metadata = manager.get_dataset_metadata(dataset_name)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return {
        "message": message,
        "dataset_name": format_custom_dataset_name(dataset_name),
        "uploaded_files": uploaded_files,
        "total_files": len(uploaded_files),
        "dataset_metadata": metadata,
        "errors": errors,
    }


@router.post("/dataset/{dataset_name}/labels", response_model=LabelResult)
async def upload_labels(
    request: Request,
    dataset_name: str,
    file: UploadFile = File(..., description="CSV with a filename column, and text (transcripts) or emotion"),
):
    """Add transcripts or emotions to a custom dataset, so that predictions can be scored"""
    manager = _manager(request)
    table = await read_upload_with_limit(file)
    try:
        return await asyncio.to_thread(manager.set_labels, dataset_name, table)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/dataset/list", response_model=DatasetList)
async def list_custom_datasets(request: Request):
    """List all custom datasets in the current session"""
    datasets = _manager(request).list_datasets()
    return {"datasets": datasets, "total_datasets": len(datasets)}


@router.get("/dataset/{dataset_name}/metadata", response_model=DatasetInfo)
async def get_dataset_metadata(request: Request, dataset_name: str):
    """Get metadata for a specific custom dataset"""
    return _dataset_or_404(_manager(request), dataset_name)


@router.get("/dataset/{dataset_name}/files", response_model=DatasetFiles)
async def list_dataset_files(request: Request, dataset_name: str):
    """List all files in a specific custom dataset"""
    info = _dataset_or_404(_manager(request), dataset_name)
    return {"dataset_name": info["formatted_name"], "original_name": dataset_name,
            "files": info["files"], "total_files": info["total_files"]}


@router.delete("/dataset/{dataset_name}", response_model=DatasetDeleted)
async def delete_custom_dataset(request: Request, dataset_name: str):
    """Delete a custom dataset and all its files"""
    try:
        deleted = _manager(request).delete_dataset(dataset_name)
    except ValueError:
        deleted = False
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_name}' not found")
    return {"message": f"Dataset '{dataset_name}' deleted successfully", "dataset_name": dataset_name}


@router.get("/dataset/{dataset_name}/files/{filename}")
@router.head("/dataset/{dataset_name}/files/{filename}")
async def serve_dataset_file(request: Request, dataset_name: str, filename: str):
    """Serve an audio file from a custom dataset"""
    try:
        path = _manager(request).resolve_file_path(dataset_name, filename)
    except (FileNotFoundError, ValueError):
        raise HTTPException(status_code=404, detail=f"File '{filename}' not found in dataset '{dataset_name}'")
    return ranged_file_response(request, path, MEDIA_TYPES.get(path.suffix.lower(), "application/octet-stream"), headers={
        "Cache-Control": "private, max-age=3600",
        "Content-Disposition": f'inline; filename="{path.name}"',
        "X-Content-Type-Options": "nosniff",
    })


@router.post("/dataset/cleanup")
async def cleanup_session(request: Request):
    """Clean up all datasets for the current session (for testing/debugging)"""
    success = await asyncio.to_thread(cleanup_session_datasets, get_session_id(request))
    return {"message": f"Session cleanup {'successful' if success else 'failed'}", "success": success}
