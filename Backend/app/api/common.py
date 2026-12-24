"""Helpers shared by the routes."""
import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

from fastapi import HTTPException, Request

from app.core.security import UPLOAD_DIR, resolve_upload_path
from app.services import own_models
from app.services.dataset_service import resolve_file
from app.services.model_registry import OWN, ModelSpec, get_model
from app.services.whisper_analysis import NoSpeechError

logger = logging.getLogger(__name__)

# Files are worked through one after another and their results kept, so clients start a job for
# large selections first and then ask for the whole; this only stops absurd requests
MAX_BATCH_FILES = 20_000


def batch_or_400(filenames: list[str]) -> list[str]:
    """The files of a batch request, once they are known to be of sensible number."""
    if not filenames:
        raise HTTPException(status_code=400, detail="No filenames provided")
    if len(filenames) > MAX_BATCH_FILES:
        raise HTTPException(status_code=400, detail=f"Too many files. Maximum {MAX_BATCH_FILES} files per batch.")
    return filenames


def upload_path_or_404(file_path: str) -> Path:
    """Client-supplied paths may only point at files directly inside uploads/."""
    try:
        return resolve_upload_path(file_path)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Audio file not found")


def get_session_id(request: Request) -> Optional[str]:
    """Session id set by SessionMiddleware, if any."""
    return getattr(request.state, "sid", None)


def batch_file(dataset: Optional[str], filename: str, session_id: Optional[str]) -> Path:
    """One file of a batch: of a dataset, or an upload. FileNotFoundError or ValueError if there is none."""
    if dataset:
        return resolve_file(dataset, filename, session_id)
    # Only files directly inside uploads/ (no absolute paths or ../)
    return resolve_upload_path(str(UPLOAD_DIR / filename))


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


def model_or_400(request: Request, model: Optional[str], task: Optional[str] = None) -> ModelSpec:
    """The model with this id, if there is one that the session may use."""
    try:
        if model and model.startswith(OWN):
            own_models.get(model, get_session_id(request))
        return get_model(model, task)
    except own_models.OwnModelError as e:
        raise HTTPException(status_code=e.status, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@contextmanager
def failures_as_http(failure: str, value_error: int = 400):
    """What goes wrong inside becomes an error response: `failure` says what it was about."""
    try:
        yield
    except HTTPException:
        raise
    except NoSpeechError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except own_models.OwnModelError as e:
        raise HTTPException(status_code=e.status, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=value_error, detail=str(e))
    except Exception as e:
        logger.exception(failure)
        raise HTTPException(status_code=500, detail=f"{failure}: {e}")
