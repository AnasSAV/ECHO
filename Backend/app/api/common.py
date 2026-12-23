"""Helpers shared by the model routes."""
from pathlib import Path
from typing import Optional

from fastapi import HTTPException, Request
from pydantic import BaseModel

from app.core.security import resolve_upload_path
from app.services.dataset_service import resolve_file
from app.services.model_registry import ModelSpec, get_model


# Files are worked through one after another and their results kept, so clients send large
# selections in parts first and then ask for the whole; this only stops absurd requests
MAX_BATCH_FILES = 5000


def batch_or_400(filenames) -> list[str]:
    """The files of a batch request, once they are known to be a list of sensible length."""
    if not isinstance(filenames, list) or not filenames:
        raise HTTPException(status_code=400, detail="No filenames provided")
    if len(filenames) > MAX_BATCH_FILES:
        raise HTTPException(status_code=400, detail=f"Too many files. Maximum {MAX_BATCH_FILES} files per batch.")
    return filenames


class AudioRequest(BaseModel):
    """A model and the audio it is asked about: an upload, or a file of a dataset."""
    model: str
    file_path: Optional[str] = None
    dataset: Optional[str] = None
    dataset_file: Optional[str] = None


def upload_path_or_404(file_path: str) -> Path:
    """Client-supplied paths may only point at files directly inside uploads/."""
    try:
        return resolve_upload_path(file_path)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Audio file not found")


def get_session_id(request: Request) -> Optional[str]:
    """Session id set by SessionMiddleware, if any."""
    return getattr(request.state, "sid", None)


def audio_path_or_404(request: Request, file_path: Optional[str], dataset: Optional[str],
                      dataset_file: Optional[str]) -> Path:
    """The audio file a request refers to."""
    if file_path:
        path = upload_path_or_404(file_path)
    elif dataset and dataset_file:
        try:
            path = resolve_file(dataset, dataset_file, get_session_id(request))
        except (FileNotFoundError, ValueError) as e:
            raise HTTPException(status_code=404, detail=str(e))
    else:
        raise HTTPException(
            status_code=400,
            detail="Missing audio reference. Provide either 'file_path' or 'dataset' + 'dataset_file'.",
        )
    if not path.exists():
        raise HTTPException(status_code=404, detail="Audio file not found")
    return path


def model_or_400(model: Optional[str], task: Optional[str] = None) -> ModelSpec:
    try:
        return get_model(model, task)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
