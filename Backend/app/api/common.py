"""Helpers shared by the model routes."""
from pathlib import Path
from typing import Optional

from fastapi import HTTPException, Request

from app.core.security import resolve_upload_path


def upload_path_or_404(file_path: str) -> Path:
    """Client-supplied paths may only point at files directly inside uploads/."""
    try:
        return resolve_upload_path(file_path)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Audio file not found")


def get_session_id(request: Request) -> Optional[str]:
    """Session id set by SessionMiddleware, if any."""
    return getattr(request.state, "sid", None)
